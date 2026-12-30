/// Identifies the files that a ``ModelLoader`` loads.
///
/// The fields are separate, so that no text in a path, a name, or a version
/// can make two different sources look alike.
/// The key compares the UTF-8 bytes of each field,
/// as ``Identifier`` does,
/// because `String` treats canonically equivalent text as equal:
/// a version or a path in composed form and in decomposed form
/// are different keys, as they are different identifiers.
struct ModelLoaderKey: Hashable, Sendable {
    /// Where the files come from.
    enum Source: Hashable, Sendable {
        /// A repository on a model hub.
        case hub

        /// A directory on disk.
        case directory

        /// A single file on disk.
        case file
    }

    let source: Source

    /// The UTF-8 bytes of the repository of a hub model, or of the path of a directory or a file.
    let location: [UInt8]

    /// The UTF-8 bytes of the commit of a hub model, or of the version of a directory or a file.
    let version: [UInt8]

    /// The client that downloads a hub model, if the caller supplied one.
    ///
    /// A model with its own client loads with that client,
    /// so it doesn't share a loader with a model that uses another client,
    /// which could fail where its own client wouldn't.
    /// The loader holds the client for as long as the process runs,
    /// so no other client can receive the same identifier.
    let client: ObjectIdentifier?

    init(source: Source, location: String, version: String, client: ObjectIdentifier? = nil) {
        self.source = source
        self.location = Array(location.utf8)
        self.version = Array(version.utf8)
        self.client = client
    }
}

/// Loads a value once and shares it between callers.
///
/// Each load has a generation.
/// A load's own task publishes its result, exactly once,
/// and only if its generation is still the current one.
/// So a load that ``unload()`` abandoned,
/// or that a newer load replaced,
/// can't change the loader's state when it finally ends,
/// even if it ignores cancellation.
final class ModelLoader<Container: Sendable>: Sendable {
    enum State: Equatable {
        case notLoaded
        case loaded
        case failed(String)
    }

    private struct Storage {
        /// Identifies the current load; ``unload()`` also advances it.
        var generation: UInt64 = 0
        var container: Container?
        var task: Task<Container, any Error>?
        var failure: String?
        /// The number of callers that have joined the current load.
        var waiters = 0
    }

    private enum Step {
        case ready(Container)
        case wait(Task<Container, any Error>)
    }

    /// Runs a load, with what the caller that starts it needs before and after it.
    typealias Scope = @Sendable (_ load: @Sendable () async throws -> Container) async throws -> Container

    private let load: @Sendable () async throws -> Container
    private let storage = Locked(Storage())

    init(load: @escaping @Sendable () async throws -> Container) {
        self.load = load
    }

    var state: State {
        storage.withLock { storage in
            if storage.container != nil { return .loaded }
            if let failure = storage.failure { return .failed(failure) }
            return .notLoaded
        }
    }

    /// The number of callers that have joined the load that is running now.
    var waiterCount: Int {
        storage.withLock { $0.waiters }
    }

    /// Returns the loaded value, and starts one load if none is running.
    ///
    /// Callers that arrive during a load wait for that load.
    /// A caller receives the value of the load that it waited for,
    /// even if ``unload()`` abandoned that load in the meantime.
    /// If an abandoned load fails, the caller joins or starts another load,
    /// because the error can come from the cancellation, which the caller didn't ask for.
    ///
    /// A cancelled caller throws `CancellationError` at once.
    /// The load continues, even if no caller waits for it,
    /// and the loader keeps its value for the next caller.
    ///
    /// - Parameter scope: A function that runs the load, if this call starts one.
    ///   It ends when the load does, which can be after this call ends.
    func container(in scope: @escaping Scope = { try await $0() }) async throws -> Container {
        while true {
            switch try nextStep(scope) {
            case .ready(let container):
                return container
            case .wait(let task):
                do {
                    return try await Self.value(of: task)
                } catch {
                    try Task.checkCancellation()
                    // Only `unload()` cancels a load's task.
                    guard task.isCancelled else { throw error }
                }
            }
        }
    }

    /// Waits for a load, and stops waiting when the calling task is cancelled.
    ///
    /// Waiting for `Task.value` ends only when that task does,
    /// so another task waits for it and passes the result to a stream,
    /// which ends when its reader is cancelled.
    private static func value(of load: Task<Container, any Error>) async throws -> Container {
        let (results, continuation) = AsyncThrowingStream<Container, any Error>.makeStream()
        Task {
            continuation.yield(with: await load.result)
            continuation.finish()
        }
        for try await container in results {
            try Task.checkCancellation()
            return container
        }
        throw CancellationError()
    }

    /// Returns the loaded value, or the running load, which it starts if there is none.
    ///
    /// The check for cancellation is inside the lock.
    /// Outside it, a caller could be cancelled after the check, and ``unload()`` could run,
    /// and the caller would then start a load that no caller waits for.
    private func nextStep(_ scope: @escaping Scope) throws -> Step {
        try storage.withLock { storage -> Step in
            try Task.checkCancellation()
            if let container = storage.container { return .ready(container) }
            if let task = storage.task {
                storage.waiters += 1
                return .wait(task)
            }
            storage.generation &+= 1
            storage.failure = nil
            storage.waiters = 1
            let generation = storage.generation
            let task = Task { [self] in
                do {
                    let container = try await scope(load)
                    publish(generation) { $0.container = container }
                    return container
                } catch {
                    let failure = String(describing: error)
                    publish(generation) { $0.failure = failure }
                    throw error
                }
            }
            storage.task = task
            return .wait(task)
        }
    }

    /// Cancels and abandons any running load, and releases the value.
    ///
    /// The next call to ``container()`` starts a new load,
    /// and so does a caller whose load ends with an error because of the cancellation.
    func unload() {
        storage.withLock { storage in
            storage.generation &+= 1
            storage.container = nil
            storage.failure = nil
            storage.waiters = 0
            storage.task?.cancel()
            storage.task = nil
        }
    }

    /// Applies the result of a load, if that load is still the current one.
    private func publish(_ generation: UInt64, _ result: (inout Storage) -> Void) {
        storage.withLock { storage in
            guard storage.generation == generation else { return }
            storage.task = nil
            storage.waiters = 0
            result(&storage)
        }
    }
}
