#if canImport(Network)
    import Foundation
    import Testing

    @testable import AnyEmbeddingModel

    /// An error for a wait in a test that didn't finish in time.
    private struct WaitTimedOut: Error, CustomStringConvertible {
        let description: String
    }

    /// Waits for a condition, and throws if it doesn't become true in time.
    private func waitUntil(
        _ description: String,
        _ condition: () -> Bool
    ) async throws {
        let clock = ContinuousClock()
        let deadline = clock.now.advanced(by: .seconds(10))
        while !condition() {
            guard clock.now < deadline else { throw WaitTimedOut(description: description) }
            await Task.yield()
        }
    }

    /// A load that ends only when a test tells it to, and ignores cancellation.
    private final class StubLoad: Sendable {
        private struct Failure: Error, CustomStringConvertible {
            var description: String { "stub failure" }
        }

        private struct State {
            var continuations: [CheckedContinuation<Int, any Error>?] = []
            /// Whether the test has ended, so that a load fails as soon as it starts.
            var isFinished = false
        }

        private let state = TestLock(State())

        /// Each load's value is its position, starting at 0.
        func load() async throws -> Int {
            try await withCheckedThrowingContinuation { continuation in
                let isFinished = state.withLock { state in
                    state.continuations.append(state.isFinished ? nil : continuation)
                    return state.isFinished
                }
                if isFinished { continuation.resume(throwing: Failure()) }
            }
        }

        var started: Int { state.withLock { $0.continuations.count } }

        func waitForStart(_ count: Int) async throws {
            try await waitUntil("load \(count) to start") { started >= count }
        }

        func succeed(_ index: Int) {
            take(index)?.resume(returning: index)
        }

        func fail(_ index: Int) {
            take(index)?.resume(throwing: Failure())
        }

        /// Ends every load that a test left running, and every load that starts later,
        /// so that no task waits forever.
        func completeRemaining() {
            let remaining = state.withLock { state in
                state.isFinished = true
                defer { state.continuations = state.continuations.map { _ in nil } }
                return state.continuations.compactMap { $0 }
            }
            for continuation in remaining {
                continuation.resume(throwing: Failure())
            }
        }

        private func take(_ index: Int) -> CheckedContinuation<Int, any Error>? {
            state.withLock { state in
                defer { state.continuations[index] = nil }
                return state.continuations[index]
            }
        }
    }

    /// A caller of a loader, with a result that a test can wait for with a limit.
    private final class Caller: Sendable {
        private let result = TestLock<Result<Int, any Error>?>(nil)
        private let task: Task<Void, Never>

        init(_ loader: ModelLoader<Int>) {
            let result = self.result
            task = Task {
                let outcome = await Task { try await loader.container() }.result
                result.withLock { $0 = outcome }
            }
        }

        private func outcome() async throws -> Result<Int, any Error> {
            try await waitUntil("a caller to finish") { result.withLock { $0 != nil } }
            guard let outcome = result.withLock({ $0 }) else {
                throw WaitTimedOut(description: "a caller's result")
            }
            return outcome
        }

        func value() async throws -> Int {
            try await outcome().get()
        }

        func failed() async throws -> Bool {
            if case .failure = try await outcome() { return true }
            return false
        }
    }

    /// A caller of a loader that a test can cancel.
    private final class CancellableCaller: Sendable {
        private let result = TestLock<Result<Int, any Error>?>(nil)
        private let task: Task<Void, Never>

        /// - Parameters:
        ///   - isCancelled: Whether the caller is cancelled before it calls the loader.
        ///   - scope: What the caller runs a load in, if it starts one.
        init(
            _ loader: ModelLoader<Int>,
            isCancelled: Bool = false,
            scope: @escaping ModelLoader<Int>.Scope = { try await $0() }
        ) {
            let result = self.result
            task = Task {
                if isCancelled { withUnsafeCurrentTask { $0?.cancel() } }
                do {
                    let value = try await loader.container(in: scope)
                    result.withLock { $0 = .success(value) }
                } catch {
                    result.withLock { $0 = .failure(error) }
                }
            }
        }

        func cancel() { task.cancel() }

        /// Returns the error that the caller received, or `nil` if it received a value.
        func error() async throws -> (any Error)? {
            try await waitUntil("a cancelled caller to finish") { result.withLock { $0 != nil } }
            if case .failure(let error) = result.withLock({ $0 }) { return error }
            return nil
        }
    }

    @Suite("ModelLoader")
    struct ModelLoaderTests {
        private let stub: StubLoad
        private let loader: ModelLoader<Int>

        init() {
            let stub = StubLoad()
            self.stub = stub
            loader = ModelLoader { try await stub.load() }
        }

        /// Runs a test, and ends every started load afterward, even if the test fails.
        private func run(_ body: () async throws -> Void) async throws {
            defer { stub.completeRemaining() }
            try await body()
        }

        /// Starts callers, and returns after all of them have joined a load
        /// that has `load + 1` starts.
        private func join(_ count: Int, load: Int = 0, alreadyJoined: Int = 0) async throws -> [Caller] {
            let callers = (0 ..< count).map { _ in Caller(loader) }
            try await stub.waitForStart(load + 1)
            let expected = count + alreadyJoined
            try await waitUntil("\(expected) callers to join") { loader.waiterCount == expected }
            return callers
        }

        @Test("Several waiters share one load")
        func waitersShareALoad() async throws {
            try await run {
                let callers = try await join(5)
                stub.succeed(0)
                for caller in callers {
                    #expect(try await caller.value() == 0)
                }
                #expect(stub.started == 1)
                #expect(loader.state == .loaded)
            }
        }

        @Test("A load that starts after cleanup ends at once")
        func loadAfterCleanup() async throws {
            stub.completeRemaining()
            #expect(try await Caller(loader).failed())
            #expect(stub.started == 1)
        }

        @Test("A loaded value is reused")
        func reuse() async throws {
            try await run {
                let first = try await join(1)
                stub.succeed(0)
                _ = try await first[0].value()
                #expect(try await Caller(loader).value() == 0)
                #expect(stub.started == 1)
            }
        }

        @Test("Unloading during a load leaves the loader unloaded when the load ends")
        func unloadDuringLoad() async throws {
            try await run {
                let caller = try await join(1)
                loader.unload()
                #expect(loader.state == .notLoaded)

                stub.succeed(0)
                // The caller still gets the result of the load that it waited for.
                #expect(try await caller[0].value() == 0)
                #expect(loader.state == .notLoaded)
            }
        }

        @Test("A caller that wasn't cancelled gets a value when unloading cancels its load")
        func unloadCancelsLoad() async throws {
            // The first two loads end only when they are cancelled, as a download does.
            let started = TestLock(0)
            let loader = ModelLoader<Int> {
                let index = started.withLock { count in
                    defer { count += 1 }
                    return count
                }
                if index < 2 { try await Task.sleep(for: .seconds(60)) }
                return index
            }
            let callers = (0 ..< 3).map { _ in Caller(loader) }
            for count in 1 ... 2 {
                try await waitUntil("load \(count) to start") { started.withLock { $0 } == count }
                try await waitUntil("the callers to join") { loader.waiterCount == 3 }
                loader.unload()
            }
            for caller in callers {
                #expect(try await caller.value() == 2)
            }
            #expect(started.withLock { $0 } == 3)
            #expect(loader.state == .loaded)
        }

        @Test("An abandoned failure doesn't report a failure or erase a newer load")
        func abandonedFailure() async throws {
            try await run {
                let abandoned = try await join(1)
                loader.unload()
                let current = try await join(1, load: 1)

                // The error can come from the cancellation, so the caller joins the current load.
                stub.fail(0)
                try await waitUntil("the abandoned caller to join") { loader.waiterCount == 2 }
                #expect(loader.state == .notLoaded)

                // A new caller joins the current load and doesn't start a third.
                let joined = try await join(1, load: 1, alreadyJoined: 2)
                stub.succeed(1)
                #expect(try await abandoned[0].value() == 1)
                #expect(try await current[0].value() == 1)
                #expect(try await joined[0].value() == 1)
                #expect(stub.started == 2)
                #expect(loader.state == .loaded)
            }
        }

        @Test("An abandoned success doesn't replace a newer value")
        func abandonedSuccess() async throws {
            try await run {
                let abandoned = try await join(1)
                loader.unload()
                let current = try await join(1, load: 1)

                stub.succeed(1)
                #expect(try await current[0].value() == 1)

                stub.succeed(0)
                #expect(try await abandoned[0].value() == 0)
                #expect(try await Caller(loader).value() == 1)
                #expect(stub.started == 2)
            }
        }

        @Test("A cancelled caller stops waiting at once, and the load continues for the others")
        func cancelledCaller() async throws {
            try await run {
                let others = try await join(1)
                let cancelled = CancellableCaller(loader)
                try await waitUntil("the second caller to join") { loader.waiterCount == 2 }

                cancelled.cancel()
                #expect(try await cancelled.error() is CancellationError)
                #expect(loader.state == .notLoaded)

                stub.succeed(0)
                #expect(try await others[0].value() == 0)
                #expect(stub.started == 1)
                #expect(loader.state == .loaded)
            }
        }

        @Test("A load that every caller left still ends, and the next caller uses its value")
        func loadWithoutCallers() async throws {
            try await run {
                let cancelled = CancellableCaller(loader)
                try await stub.waitForStart(1)
                cancelled.cancel()
                #expect(try await cancelled.error() is CancellationError)

                stub.succeed(0)
                #expect(try await Caller(loader).value() == 0)
                #expect(stub.started == 1)
            }
        }

        @Test("The scope of the caller that starts a load surrounds the load, even after the caller leaves")
        func loadScope() async throws {
            try await run {
                let events = TestLock<[String]>([])
                let scope: @Sendable (String) -> ModelLoader<Int>.Scope = { name in
                    { load in
                        events.withLock { $0.append("\(name) begins") }
                        defer { events.withLock { $0.append("\(name) ends") } }
                        return try await load()
                    }
                }
                let first = CancellableCaller(loader, scope: scope("first"))
                try await stub.waitForStart(1)
                let second = CancellableCaller(loader, scope: scope("second"))
                try await waitUntil("the second caller to join") { loader.waiterCount == 2 }

                first.cancel()
                #expect(try await first.error() is CancellationError)
                #expect(events.withLock { $0 } == ["first begins"])

                stub.succeed(0)
                #expect(try await second.error() == nil)
                #expect(events.withLock { $0 } == ["first begins", "first ends"])
            }
        }

        @Test("A caller that is already cancelled starts no load")
        func cancelledBeforeLoad() async throws {
            try await run {
                let cancelled = CancellableCaller(loader, isCancelled: true)
                let error = try await cancelled.error()
                #expect(error is CancellationError)
                #expect(stub.started == 0)
            }
        }

        /// The caller is cancelled near the time that it asks the loader for its next step,
        /// so a check for cancellation outside the loader's lock fails some of the rounds.
        @Test("Cancelling the only caller and then unloading leaves no load running")
        func cancelThenUnload() async {
            let clock = ContinuousClock()
            var abandoned = 0
            for round in 0 ..< 20_000 {
                let loader = ModelLoader<Int> {
                    try await Task.sleep(for: .seconds(60))
                    return 1
                }
                let isRunning = TestLock(false)
                let caller = Task.detached {
                    isRunning.withLock { $0 = true }
                    return try await loader.container()
                }
                while !isRunning.withLock({ $0 }) { await Task.yield() }
                let end = clock.now + .nanoseconds(round % 3_000)
                while clock.now < end {}
                caller.cancel()
                loader.unload()
                _ = await caller.result
                if loader.waiterCount > 0 { abandoned += 1 }
                loader.unload()
            }
            #expect(abandoned == 0)
        }

        @Test("A failure is reported, and the next call tries again")
        func retryAfterFailure() async throws {
            try await run {
                let first = try await join(1)
                stub.fail(0)
                #expect(try await first[0].failed())
                #expect(loader.state == .failed("stub failure"))

                let second = try await join(1, load: 1)
                #expect(loader.state == .notLoaded)
                stub.succeed(1)
                #expect(try await second[0].value() == 1)
                #expect(loader.state == .loaded)
            }
        }

        @Test("All waiters on a failed load fail, and the state reports one failure")
        func waitersOnAFailure() async throws {
            try await run {
                let callers = try await join(3)
                stub.fail(0)
                for caller in callers {
                    #expect(try await caller.failed())
                }
                #expect(stub.started == 1)
                #expect(loader.state == .failed("stub failure"))
            }
        }

        @Test("Unloading a loaded value makes the next call load again")
        func unloadThenReload() async throws {
            try await run {
                let first = try await join(1)
                stub.succeed(0)
                _ = try await first[0].value()

                loader.unload()
                #expect(loader.state == .notLoaded)

                let second = try await join(1, load: 1)
                stub.succeed(1)
                #expect(try await second[0].value() == 1)
            }
        }

        @Test("Unloading clears a reported failure")
        func unloadClearsFailure() async throws {
            try await run {
                let first = try await join(1)
                stub.fail(0)
                #expect(try await first[0].failed())
                loader.unload()
                #expect(loader.state == .notLoaded)
            }
        }
    }
#endif
