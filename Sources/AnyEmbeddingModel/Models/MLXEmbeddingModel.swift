#if MLX
    import Foundation
    import HuggingFace
    import MLX
    import MLXEmbedders
    import MLXHuggingFace
    import MLXLMCommon
    import Tokenizers

    /// An embedding model that runs on the GPU with MLX.
    ///
    /// The model downloads its weights and tokenizer from the Hugging Face Hub
    /// on the first embedding or on ``prewarm()``,
    /// or loads them from a local directory.
    /// The tests compare each preset with sentence-transformers at a pinned commit,
    /// for both purposes, for batches of unequal texts, and at the truncation limit.
    /// The `bgeSmallEnglish`, `allMiniLM`, and `nomicEmbedText` presets agree to a cosine similarity
    /// of at least 0.99999.
    /// `qwen3Embedding(task:)` is quantized to 4 bits, and it describes its own agreement.
    /// `MLXEmbedders` can load other models,
    /// but their results haven't been checked against a reference.
    ///
    /// The pooling method comes from the model's `1_Pooling/config.json`,
    /// or from its architecture:
    /// Qwen3 uses the last token,
    /// and EmbeddingGemma and EmbeddingGemma 2 pool and project each text themselves.
    /// If neither gives a method that this engine applies,
    /// each embedding throws ``EmbeddingError/Kind/unavailable``,
    /// because a vector from the wrong method looks like a right one.
    ///
    /// For the same reason, a model fails to load with that error
    /// if its `modules.json` lists a module that this engine doesn't apply,
    /// such as a dense layer after the pooling.
    /// EmbeddingGemma's two dense layers are its projection head, which the engine applies.
    /// The engine also rejects a module type that it doesn't know,
    /// because that module can change the vectors.
    /// A model without the file loads without this check.
    ///
    /// Use a preset, such as ``bgeSmallEnglish``,
    /// to get the dimension and prefixes of a known model:
    ///
    /// ```swift
    /// let model = MLXEmbeddingModel.bgeSmallEnglish
    /// try await model.prewarm()
    /// let vectors = try await model.embed(["I like tea."], for: .document)
    /// ```
    ///
    /// Copies of a model share one loaded copy of its weights.
    /// If a task that waits for a load is cancelled, its call throws `CancellationError` at once.
    /// The download and the load continue, because other callers can share them,
    /// with the ``gpuMemory`` of the model that started them.
    /// To cancel them too, call ``removeFromCache()``.
    ///
    /// ## Revisions
    ///
    /// A branch such as `main` can move to new weights
    /// while its name stays the same.
    /// A store that saves vectors with ``identifier``
    /// would then mix old vectors with new ones and never know.
    /// So every model has an exact version before it exists:
    ///
    /// - The presets, such as ``bgeSmallEnglish``, pin a commit.
    /// - ``init(modelId:commit:dimension:prefixes:maximumTokenCount:maximumBatchSize:hub:gpuMemory:)``
    ///   takes a full commit hash and throws for anything else.
    /// - ``resolving(modelId:revision:dimension:prefixes:maximumTokenCount:maximumBatchSize:hub:gpuMemory:)``
    ///   asks the Hub which commit a branch or tag names now,
    ///   and returns a model pinned to that commit.
    /// - ``init(directory:name:version:dimension:prefixes:maximumTokenCount:maximumBatchSize:gpuMemory:)``
    ///   takes a version that you choose for files on disk.
    public struct MLXEmbeddingModel: EmbeddingModel {
        /// The reason that the model can't embed text now.
        public enum UnavailableReason: Sendable, Hashable {
            /// The model isn't loaded yet.
            /// The next embedding or ``MLXEmbeddingModel/prewarm()`` loads it.
            case notLoaded

            /// The last load failed, with a description of the error.
            /// The next embedding tries again.
            case failedToLoad(String)
        }

        /// Limits on the cache of GPU buffers that MLX keeps for reuse,
        /// while a model loads or embeds and while no model does.
        ///
        /// This type has the same shape as `MLXLanguageModel.GPUMemoryConfiguration`
        /// in AnyLanguageModel.
        ///
        /// MLX has one cache and one limit, `MLX.Memory.cacheLimit`, for the whole process.
        /// The models in this package set that limit when a load or an embedding starts and ends,
        /// even while other code runs MLX.
        /// They replace a value that your app or another package set, and they don't restore it.
        /// For example, under ``automatic``, an embedding that ends
        /// while AnyLanguageModel's `MLXLanguageModel` generates text
        /// leaves the generation with the idle limit of 50 MB,
        /// so MLX reuses fewer buffers.
        /// The results don't change.
        /// If ``clearCacheOnEviction`` is `true`,
        /// removing a model from the cache frees the cached buffers of the whole process.
        ///
        /// The idle limit is the largest ``idleCacheLimit``
        /// of every configuration that a model has used in the process.
        ///
        /// If other code in the process uses MLX,
        /// give every model ``unconstrained``,
        /// or a configuration whose two limits are the one that the other code uses.
        public struct GPUMemoryConfiguration: Sendable, Hashable {
            /// The cache limit, in bytes, while at least one model loads or embeds.
            public var activeCacheLimit: Int

            /// The cache limit, in bytes, while no model loads or embeds.
            public var idleCacheLimit: Int

            /// Whether removing a model from the cache also clears MLX's cached GPU buffers,
            /// when no model is loading or embedding.
            public var clearCacheOnEviction: Bool

            /// Creates a configuration.
            ///
            /// - Parameters:
            ///   - activeCacheLimit: The cache limit, in bytes, while a model loads or embeds.
            ///   - idleCacheLimit: The cache limit, in bytes, while no model loads or embeds.
            ///   - clearCacheOnEviction: Whether removing a model from the cache
            ///     also clears MLX's cached GPU buffers.
            public init(
                activeCacheLimit: Int,
                idleCacheLimit: Int,
                clearCacheOnEviction: Bool = true
            ) {
                self.activeCacheLimit = activeCacheLimit
                self.idleCacheLimit = idleCacheLimit
                self.clearCacheOnEviction = clearCacheOnEviction
            }

            /// A configuration that scales the active limit with the device's memory
            /// and keeps the idle limit small, to reduce memory pressure in the background.
            public static var automatic: GPUMemoryConfiguration {
                let gigabytes = ProcessInfo.processInfo.physicalMemory / (1024 * 1024 * 1024)
                let active: Int
                switch gigabytes {
                case ..<4: active = 128_000_000
                case ..<6: active = 256_000_000
                case ..<8: active = 512_000_000
                default: active = 768_000_000
                }
                return .init(activeCacheLimit: active, idleCacheLimit: 50_000_000, clearCacheOnEviction: true)
            }

            /// A configuration that leaves the cache effectively unlimited,
            /// for an app that prefers reusing buffers to reclaiming memory.
            public static var unconstrained: GPUMemoryConfiguration {
                .init(activeCacheLimit: Int.max, idleCacheLimit: Int.max, clearCacheOnEviction: false)
            }
        }

        /// The repository of the model on the Hugging Face Hub,
        /// such as `"BAAI/bge-small-en-v1.5"`.
        public let modelId: String

        /// The exact version of the model:
        /// a full commit hash for a model from the Hub,
        /// or the version that you chose for a model in a local directory.
        ///
        /// After ``resolving(modelId:revision:dimension:prefixes:maximumTokenCount:maximumBatchSize:hub:gpuMemory:)``,
        /// save this value and pass it to
        /// ``init(modelId:commit:dimension:prefixes:maximumTokenCount:maximumBatchSize:hub:gpuMemory:)``
        /// to skip the branch lookup next time.
        /// Loading the model still requires its files.
        public let revision: String

        /// The Hugging Face Hub client that downloads the model,
        /// or `nil` for the default client.
        ///
        /// A model from a local directory has none.
        public let hub: HubClient?

        /// A local directory with the model files,
        /// or `nil` to download them.
        public let directory: URL?

        /// The number of elements in each vector.
        public let dimension: Int

        /// The text that the model puts before each input.
        public let prefixes: EmbeddingPrefixes

        /// The maximum number of tokens that the model reads from one text,
        /// including special tokens.
        ///
        /// A longer text is truncated without an error.
        ///
        /// The model also stops at the architecture's own limit, if it is smaller.
        /// The model removes the tokens after the limit
        /// and keeps the last token,
        /// which is a separator or end token in most tokenizers.
        public let maximumTokenCount: Int

        /// The maximum number of texts that the model runs at one time.
        ///
        /// A larger batch uses more memory, and padding makes short texts wait for long ones.
        public let maximumBatchSize: Int

        /// A string that identifies the vectors that this model produces.
        ///
        /// The identifier has ``modelId``, ``revision``, ``dimension``,
        /// and a fingerprint of ``prefixes`` and ``maximumTokenCount``.
        public let identifier: String

        /// The limits on MLX's cache of GPU buffers while this model loads or embeds.
        ///
        /// It doesn't change the vectors, so it isn't part of ``identifier``.
        public let gpuMemory: GPUMemoryConfiguration

        /// The key of the loader that this model shares with its copies.
        let loaderKey: ModelLoaderKey

        private let loader: ModelLoader<EmbedderModelContainer>

        /// Creates a model from a commit of a Hugging Face Hub repository.
        ///
        /// - Parameters:
        ///   - modelId: The repository of the model on the Hugging Face Hub.
        ///   - commit: The full 40-character commit hash.
        ///     To start from a branch or tag name,
        ///     call ``resolving(modelId:revision:dimension:prefixes:maximumTokenCount:maximumBatchSize:hub:gpuMemory:)``.
        ///   - dimension: The number of elements in each vector.
        ///     The first embedding throws ``EmbeddingError/Kind/dimensionMismatch``
        ///     if the model produces another size.
        ///   - prefixes: The text before each query and document.
        ///   - maximumTokenCount: The maximum number of tokens that the model reads from one text.
        ///   - maximumBatchSize: The maximum number of texts that the model runs at one time.
        ///   - hub: The client that downloads the model, or `nil` for the default client.
        ///   - gpuMemory: The limits on MLX's cache of GPU buffers.
        /// - Throws: ``EmbeddingError/Kind/invalidRepository``
        ///   if `modelId` isn't of the form `namespace/name`,
        ///   or ``EmbeddingError/Kind/invalidCommit``
        ///   if `commit` isn't a full commit hash.
        public init(
            modelId: String,
            commit: String,
            dimension: Int,
            prefixes: EmbeddingPrefixes = .none,
            maximumTokenCount: Int = 512,
            maximumBatchSize: Int = 32,
            hub: HubClient? = nil,
            gpuMemory: GPUMemoryConfiguration = .automatic
        ) throws(EmbeddingError) {
            guard Self.isRepositoryID(modelId) else { throw .invalidRepository(modelId) }
            guard Self.isCommitHash(commit) else { throw .invalidCommit(commit) }
            self.init(
                pinned: modelId,
                commit: commit,
                dimension: dimension,
                prefixes: prefixes,
                maximumTokenCount: maximumTokenCount,
                maximumBatchSize: maximumBatchSize,
                hub: hub,
                gpuMemory: gpuMemory
            )
        }

        /// Creates a model from files in a local directory.
        ///
        /// The package can't tell whether the files in a directory have changed,
        /// so `version` is your promise:
        /// change it whenever you change the files,
        /// or stores will mix vectors from the old and new files.
        /// Each version loads its files once,
        /// so don't change the files of a version while it is in use.
        ///
        /// - Parameters:
        ///   - directory: A directory with the weights, the configuration, and the tokenizer.
        ///   - name: A name for the model in ``identifier``.
        ///     The identifier doesn't use the path,
        ///     so that moving the directory doesn't change it.
        ///   - version: A version that you change whenever the files change.
        ///   - dimension: The number of elements in each vector.
        ///   - prefixes: The text before each query and document.
        ///   - maximumTokenCount: The maximum number of tokens that the model reads from one text.
        ///   - maximumBatchSize: The maximum number of texts that the model runs at one time.
        ///   - gpuMemory: The limits on MLX's cache of GPU buffers.
        public init(
            directory: URL,
            name: String,
            version: String,
            dimension: Int,
            prefixes: EmbeddingPrefixes = .none,
            maximumTokenCount: Int = 512,
            maximumBatchSize: Int = 32,
            gpuMemory: GPUMemoryConfiguration = .automatic
        ) {
            precondition(!name.isEmpty, "The name must not be empty.")
            precondition(!version.isEmpty, "The version must not be empty.")
            self.init(
                modelId: name,
                revision: version,
                directory: directory,
                dimension: dimension,
                prefixes: prefixes,
                maximumTokenCount: maximumTokenCount,
                maximumBatchSize: maximumBatchSize,
                hub: nil,
                gpuMemory: gpuMemory
            )
        }

        /// Asks the Hub which commit a branch or tag names now,
        /// and returns a model pinned to that commit.
        ///
        /// This is the only call that follows a branch.
        /// The model keeps its commit for as long as it exists,
        /// so its ``identifier`` can't change under a store.
        /// If the branch moves,
        /// the next call returns a model with a different identifier,
        /// and a store embeds its memories again.
        ///
        /// This call needs the network unless `revision` is already a full commit hash.
        /// Save ``revision`` from the result and pass it to
        /// ``init(modelId:commit:dimension:prefixes:maximumTokenCount:maximumBatchSize:hub:gpuMemory:)``
        /// to skip this lookup and keep the same vectors.
        /// Loading the model still requires its files.
        ///
        /// - Parameters:
        ///   - modelId: The repository of the model on the Hugging Face Hub.
        ///   - revision: A branch, a tag, or a commit.
        ///   - dimension: The number of elements in each vector.
        ///   - prefixes: The text before each query and document.
        ///   - maximumTokenCount: The maximum number of tokens that the model reads from one text.
        ///   - maximumBatchSize: The maximum number of texts that the model runs at one time.
        ///   - hub: The client that asks the Hub and downloads the model,
        ///     or `nil` for the default client.
        ///   - gpuMemory: The limits on MLX's cache of GPU buffers.
        /// - Returns: A model pinned to the commit.
        /// - Throws: ``EmbeddingError/Kind/invalidResponse`` if the Hub reports no commit,
        ///   ``EmbeddingError/Kind/invalidRepository`` if `modelId` isn't of the form `namespace/name`,
        ///   or an error from the Hub client if the request fails.
        public static func resolving(
            modelId: String,
            revision: String = "main",
            dimension: Int,
            prefixes: EmbeddingPrefixes = .none,
            maximumTokenCount: Int = 512,
            maximumBatchSize: Int = 32,
            hub: HubClient? = nil,
            gpuMemory: GPUMemoryConfiguration = .automatic
        ) async throws -> MLXEmbeddingModel {
            let commit: String
            guard isRepositoryID(modelId), let repository = Repo.ID(rawValue: modelId) else {
                throw EmbeddingError.invalidRepository(modelId)
            }
            if isCommitHash(revision) {
                commit = revision
            } else {
                let model = try await (hub ?? HubClient()).getModel(repository, revision: revision)
                guard let sha = model.sha, isCommitHash(sha) else {
                    throw EmbeddingError.invalidResponse(
                        "The Hub reported no commit for \(modelId) at \(revision)."
                    )
                }
                commit = sha
            }
            return MLXEmbeddingModel(
                pinned: modelId,
                commit: commit,
                dimension: dimension,
                prefixes: prefixes,
                maximumTokenCount: maximumTokenCount,
                maximumBatchSize: maximumBatchSize,
                hub: hub,
                gpuMemory: gpuMemory
            )
        }

        /// Returns whether `string` names a Hub repository:
        /// a namespace and a name, separated by one slash,
        /// each made of ASCII letters, digits, `-`, `_`, and `.`,
        /// and neither of them `.` or `..`.
        ///
        /// `Repo.ID` accepts any text with a slash, such as an absolute path,
        /// so both of the model's Hub entry points use this check instead.
        static func isRepositoryID(_ string: String) -> Bool {
            let parts = string.split(separator: "/", omittingEmptySubsequences: false)
            guard parts.count == 2 else { return false }
            return parts.allSatisfy { part in
                !part.isEmpty && part != "." && part != ".."
                    && part.utf8.allSatisfy { byte in
                        switch byte {
                        case 0x30 ... 0x39, 0x41 ... 0x5A, 0x61 ... 0x7A, 0x2D, 0x2E, 0x5F: true
                        default: false
                        }
                    }
            }
        }

        /// Returns whether `string` is a full, lowercase, 40-character commit hash.
        static func isCommitHash(_ string: String) -> Bool {
            string.utf8.count == 40
                && string.utf8.allSatisfy { (48 ... 57).contains($0) || (97 ... 102).contains($0) }
        }

        /// Creates a model from a commit that is already known to be valid.
        private init(
            pinned modelId: String,
            commit: String,
            dimension: Int,
            prefixes: EmbeddingPrefixes = .none,
            maximumTokenCount: Int = 512,
            maximumBatchSize: Int = 32,
            hub: HubClient? = nil,
            gpuMemory: GPUMemoryConfiguration = .automatic
        ) {
            self.init(
                modelId: modelId,
                revision: commit,
                directory: nil,
                dimension: dimension,
                prefixes: prefixes,
                maximumTokenCount: maximumTokenCount,
                maximumBatchSize: maximumBatchSize,
                hub: hub,
                gpuMemory: gpuMemory
            )
        }

        private init(
            modelId: String,
            revision: String,
            directory: URL?,
            dimension: Int,
            prefixes: EmbeddingPrefixes,
            maximumTokenCount: Int,
            maximumBatchSize: Int,
            hub: HubClient?,
            gpuMemory: GPUMemoryConfiguration
        ) {
            precondition(dimension > 0, "The dimension must be greater than zero.")
            precondition(maximumTokenCount > 1, "The token count must be greater than one.")
            precondition(maximumBatchSize > 0, "The batch size must be greater than zero.")
            self.modelId = modelId
            self.revision = revision
            self.directory = directory
            self.dimension = dimension
            self.prefixes = prefixes
            self.maximumTokenCount = maximumTokenCount
            self.maximumBatchSize = maximumBatchSize
            self.gpuMemory = gpuMemory
            self.hub = hub
            self.identifier = Identifier.make(
                engine: "mlx",
                model: modelId,
                revision: revision,
                dimension: dimension,
                settings: [prefixes.query, prefixes.document, String(maximumTokenCount), "pool-v3"]
            )
            // A local version is part of the key,
            // so that a new version of a directory loads its new files,
            // and so is an explicit Hub client,
            // so that a model loads with the client that it was given.
            let key = ModelLoaderKey(
                source: directory == nil ? .hub : .directory,
                location: directory?.path ?? modelId,
                version: revision,
                client: hub.map(ObjectIdentifier.init)
            )
            self.loaderKey = key
            self.loader = LoaderRegistry.loader(for: key) {
                let tokenizerLoader = #huggingFaceTokenizerLoader()
                let container: EmbedderModelContainer
                if let directory {
                    try Self.checkModules(in: directory)
                    container = try await EmbedderModelFactory.shared.loadContainer(
                        from: directory,
                        using: tokenizerLoader
                    )
                } else {
                    let downloader = if let hub { #hubDownloader(hub) } else { #hubDownloader() }
                    try await Self.checkModules(of: modelId, revision: revision, from: downloader)
                    container = try await EmbedderModelFactory.shared.loadContainer(
                        from: downloader,
                        using: tokenizerLoader,
                        configuration: ModelConfiguration(id: modelId, revision: revision)
                    )
                }
                try await container.perform { context in try Self.checkModules(of: context) }
                return container
            }
        }

        // MARK: Presets

        /// BAAI's `bge-small-en-v1.5`: 384 dimensions, CLS pooling, with a query instruction.
        public static var bgeSmallEnglish: MLXEmbeddingModel {
            MLXEmbeddingModel(
                pinned: "BAAI/bge-small-en-v1.5",
                commit: "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
                dimension: 384,
                prefixes: .bge
            )
        }

        /// Sentence Transformers' `all-MiniLM-L6-v2`: 384 dimensions, mean pooling, no prefixes.
        public static var allMiniLM: MLXEmbeddingModel {
            MLXEmbeddingModel(
                pinned: "sentence-transformers/all-MiniLM-L6-v2",
                commit: "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
                dimension: 384,
                maximumTokenCount: 256
            )
        }

        /// Nomic's `nomic-embed-text-v1.5`: 768 dimensions, mean pooling,
        /// with a prefix for each purpose.
        public static var nomicEmbedText: MLXEmbeddingModel {
            MLXEmbeddingModel(
                pinned: "nomic-ai/nomic-embed-text-v1.5",
                commit: "e9b6763023c676ca8431644204f50c2b100d9aab",
                dimension: 768,
                prefixes: .nomic
            )
        }

        /// Qwen's `Qwen3-Embedding-0.6B`, quantized to 4 bits by the MLX community:
        /// 1,024 dimensions, last-token pooling, with an instruction before each query.
        ///
        /// Quantization changes the vectors.
        /// Compared with the full-precision model in sentence-transformers,
        /// the cosine similarity is at least 0.955 for ordinary sentences,
        /// and as low as 0.70 for a text of one word repeated up to the token limit.
        /// Don't mix these vectors with vectors from the full-precision model;
        /// the two models have different identifiers.
        ///
        /// - Parameter task: The task description in the query instruction.
        public static func qwen3Embedding(
            task: String = "Given a web search query, retrieve relevant passages that answer the query"
        ) -> MLXEmbeddingModel {
            MLXEmbeddingModel(
                pinned: "mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ",
                commit: "6c3ae70858513f1a78e9cdca3cae330d9075cd2a",
                dimension: 1024,
                prefixes: .qwen3(task: task)
            )
        }

        // MARK: EmbeddingModel

        /// Whether the weights are in memory.
        ///
        /// A model that isn't loaded is still usable:
        /// the next embedding loads it.
        public var availability: Availability<UnavailableReason> {
            switch loader.state {
            case .loaded: .available
            case .failed(let description): .unavailable(.failedToLoad(description))
            case .notLoaded: .unavailable(.notLoaded)
            }
        }

        /// Downloads and loads the model, and checks its ``dimension``.
        ///
        /// - Throws: ``EmbeddingError/Kind/dimensionMismatch``
        ///   if the model produces vectors of another size than ``dimension``,
        ///   or ``EmbeddingError/Kind/unavailable`` if the model's pooling method is unknown.
        public func prewarm() async throws {
            _ = try await embed(["dimension check"], for: .document)
        }

        /// Returns the local directory of the model files,
        /// and downloads and loads the model if it isn't loaded.
        public func modelDirectory() async throws -> URL {
            try await withGPUMemoryScope { try await loadedContainer().modelDirectory }
        }

        /// Removes this model's weights from the shared cache and cancels any load in progress.
        ///
        /// The removal applies to every copy of this model,
        /// including copies that exist already.
        /// A caller that is waiting for a load still receives a model:
        /// if the load ends before the cancellation stops it,
        /// the caller receives that load's result, which isn't cached;
        /// otherwise, the caller loads the weights again, and that result is cached.
        /// To stop a caller, cancel its task.
        /// The next embedding also loads the weights again.
        public func removeFromCache() async {
            loader.unload()
            GPUMemoryManager.shared.evictIfSafe()
        }

        /// Removes the weights of every MLX embedding model from the shared cache
        /// and cancels every load in progress.
        ///
        /// Models that exist already observe the removal,
        /// and their next embedding loads the weights again.
        /// So does an embedding that is waiting for a load that this method cancels.
        public static func removeAllFromCache() async {
            LoaderRegistry.unloadAll()
            GPUMemoryManager.shared.evictIfSafe()
        }

        /// Returns a vector for each text, and loads the model if it isn't loaded.
        ///
        /// A batch larger than ``maximumBatchSize`` runs in several groups, one after another.
        ///
        /// - Throws: ``EmbeddingError/Kind/unavailable`` if the model's pooling method is unknown,
        ///   another ``EmbeddingError``, or an error from loading the model.
        public func embed(_ texts: [String], for purpose: EmbeddingPurpose) async throws -> [[Float]] {
            try Vectors.validate(texts)
            guard !texts.isEmpty else { return [] }
            return try await withGPUMemoryScope {
                let container = try await loadedContainer()
                var vectors: [[Float]] = []
                vectors.reserveCapacity(texts.count)
                for batch in Vectors.batches(texts, size: maximumBatchSize) {
                    try Task.checkCancellation()
                    let inputs = batch.map { prefixes.apply(to: $0, for: purpose) }
                    let limit = maximumTokenCount
                    let prefix = prefixes[purpose]
                    let batchVectors = try await container.perform { context in
                        try Self.run(inputs, prefix: prefix, maximumTokenCount: limit, context: context)
                    }
                    vectors += try Vectors.normalized(
                        batchVectors,
                        count: batch.count,
                        dimension: dimension,
                        firstIndex: batch.startIndex
                    )
                }
                return vectors
            }
        }

        /// Returns the loaded model, and loads it if it isn't loaded.
        ///
        /// A load that this call starts has a scope of its own with this model's cache limits,
        /// because it can outlast the call.
        private func loadedContainer() async throws -> EmbedderModelContainer {
            try await loader.container(in: { load in try await withGPUMemoryScope(load) })
        }

        /// Runs `body` with this model's active cache limit,
        /// and restores the idle limit when `body` returns, throws, or is cancelled,
        /// unless another call is still active.
        private func withGPUMemoryScope<Result>(_ body: () async throws -> Result) async throws -> Result {
            let scope = GPUMemoryManager.shared.markActive(gpuMemory)
            defer { GPUMemoryManager.shared.markIdle(scope: scope) }
            return try await body()
        }

        /// Returns the token IDs that the model reads for each text,
        /// with the prefix for `purpose` and after truncation.
        func tokenIDs(
            for texts: [String],
            purpose: EmbeddingPurpose
        ) async throws -> [[Int]] {
            let container = try await withGPUMemoryScope { try await loadedContainer() }
            let inputs = texts.map { prefixes.apply(to: $0, for: purpose) }
            let maximumTokenCount = maximumTokenCount
            return await container.perform { context in
                let limit = min(maximumTokenCount, context.model.maxPositionEmbeddings ?? .max)
                return Self.tokenIDs(inputs, limit: limit, tokenizer: context.tokenizer)
            }
        }

        private static func tokenIDs(
            _ inputs: [String],
            limit: Int,
            tokenizer: any MLXLMCommon.Tokenizer
        ) -> [[Int]] {
            inputs.map {
                Vectors.truncated(tokenizer.encode(text: $0, addSpecialTokens: true), limit: limit)
            }
        }

        /// Tokenizes, pads, and runs one batch, and pools the hidden states.
        ///
        /// - Parameters:
        ///   - inputs: The texts, each with `prefix` before it.
        ///   - prefix: The prefix, which some models leave out of the pooling.
        static func run(
            _ inputs: [String],
            prefix: String = "",
            maximumTokenCount: Int,
            context: EmbedderModelContext
        ) throws -> [[Float]] {
            let tokenizer = context.tokenizer
            let usesPooledOutput = poolsText(context.model)
            // A model that pools each text itself doesn't need a file that can be read.
            let file = usesPooledOutput ? try? poolingFile(for: context) : try poolingFile(for: context)
            let strategy = usesPooledOutput ? .none : try file?.strategy() ?? context.pooling.strategy
            let limit = min(maximumTokenCount, context.model.maxPositionEmbeddings ?? .max)
            let tokens = tokenIDs(inputs, limit: limit, tokenizer: tokenizer)
            var excludedCount = 0
            if file?.includesPrompt == false, !prefix.isEmpty {
                guard !usesPooledOutput else {
                    throw EmbeddingError.unavailable(
                        "The model's 1_Pooling/config.json leaves the prompt out of the pooling, "
                            + "and this model pools the whole text itself. Use the model without prefixes."
                    )
                }
                excludedCount = try promptTokenCount(prefix, limit: limit, tokenizer: tokenizer)
                guard tokens.allSatisfy({ $0.count > excludedCount }) else {
                    throw EmbeddingError.unavailable(
                        "The model leaves the prefix out of the pooling, "
                            + "and the prefix fills the limit of \(limit) tokens, so no token is left to pool."
                    )
                }
            }
            let length = tokens.map(\.count).max() ?? 0
            let padding = tokenizer.eosTokenId ?? 0
            var ids: [Int32] = []
            var mask: [Int32] = []
            ids.reserveCapacity(tokens.count * length)
            mask.reserveCapacity(tokens.count * length)
            for row in tokens {
                ids += row.map(Int32.init) + Array(repeating: Int32(padding), count: length - row.count)
                mask +=
                    Array(repeating: 1, count: row.count) + Array(repeating: 0, count: length - row.count)
            }
            let shape = [tokens.count, length]
            let inputIds = MLXArray(ids, shape)
            let attentionMask = MLXArray(mask, shape)
            let output = context.model(
                inputIds,
                positionIds: nil,
                tokenTypeIds: MLXArray.zeros(like: inputIds),
                attentionMask: attentionMask
            )
            let pooled: MLXArray
            if usesPooledOutput, let vectors = output.pooledOutput {
                pooled = vectors
            } else {
                guard let hidden = output.hiddenStates else {
                    throw EmbeddingError.invalidResponse("The model returned no hidden states.")
                }
                pooled = try pool(hidden, mask: attentionMask, strategy: strategy, excluding: excludedCount)
            }
            // Indexing `pooled` makes a new lazy array, and reading it waits for another evaluation,
            // so read the whole batch at once. `asArray` returns the rows in order, without gaps.
            let values = pooled.asArray(Float.self)
            let size = values.count / tokens.count
            return (0 ..< tokens.count).map { Array(values[$0 * size ..< ($0 + 1) * size]) }
        }

        /// Returns whether the pooled output of `model` is the vector of each text.
        ///
        /// EmbeddingGemma and EmbeddingGemma 2 pool the hidden states
        /// and pass the result through a projection head,
        /// so pooling their hidden states gives other vectors.
        /// `MLXEmbedders` also loads any other Gemma 3 model as `EmbeddingGemma`,
        /// without a projection head if the weights have none;
        /// such a model needs a pooling configuration, as other models do.
        /// The pooled output of a BERT model isn't a sentence embedding.
        private static func poolsText(_ model: any MLXEmbedders.EmbeddingModel) -> Bool {
            switch model {
            case is EmbeddingGemma2:
                true
            case let model as EmbeddingGemma:
                appliedDenseCount(model) > 0
            default:
                false
            }
        }

        /// Returns the number of dense layers that `model` applies after the pooling.
        ///
        /// Only EmbeddingGemma has such layers, and only if its weights have them.
        private static func appliedDenseCount(_ model: any MLXEmbedders.EmbeddingModel) -> Int {
            guard let model = model as? EmbeddingGemma else { return 0 }
            return model.parameters().flattened()
                .count { key, _ in key.hasPrefix("dense.") && key.hasSuffix(".weight") }
        }

        /// Checks a Hub model's modules before the download of its weights.
        ///
        /// This check only saves a download, so it ignores a download that fails:
        /// a model that is in the cache without these files still loads without a connection.
        /// ``checkModules(of:)`` checks the files again after the load.
        ///
        /// - Throws: ``EmbeddingError/Kind/unavailable`` if the engine can't apply a module.
        static func checkModules(
            of modelId: String,
            revision: String,
            from downloader: any Downloader
        ) async throws {
            let directory = try? await downloader.download(
                id: modelId,
                revision: revision,
                matching: ["modules.json", "config.json"],
                useLatest: false,
                progressHandler: { _ in }
            )
            try Task.checkCancellation()
            if let directory { try checkModules(in: directory) }
        }

        /// Checks the modules of a model in `directory` before the load of its weights.
        ///
        /// Only the weights show whether a Gemma 3 model has a projection head,
        /// so this check accepts dense layers for that architecture,
        /// and ``checkModules(of:)`` counts them after the load.
        ///
        /// - Throws: ``EmbeddingError/Kind/unavailable`` if the engine can't apply a module.
        static func checkModules(in directory: URL) throws(EmbeddingError) {
            guard let modules = try SentenceTransformersModules(directory: directory) else { return }
            let denseCount = try modules.denseCount()
            guard denseCount > 0 else { return }
            struct Configuration: Decodable {
                let modelType: String

                enum CodingKeys: String, CodingKey {
                    case modelType = "model_type"
                }
            }
            let file = directory.appendingPathComponent("config.json")
            let decoder = JSONDecoder()
            decoder.allowsJSON5 = true
            // The load reports a configuration that is missing or can't be read.
            guard let data = try? Data(contentsOf: file),
                let configuration = try? decoder.decode(Configuration.self, from: data)
            else { return }
            // `MLXEmbedders` loads these types as `EmbeddingGemma`.
            guard ["gemma3", "gemma3_text", "gemma3n"].contains(configuration.modelType) else {
                throw SentenceTransformersModules.unappliedDense(denseCount)
            }
        }

        /// Checks the modules of a loaded model, whose weights show the dense layers that it applies.
        ///
        /// - Throws: ``EmbeddingError/Kind/unavailable`` if the engine can't apply a module.
        static func checkModules(of context: EmbedderModelContext) throws(EmbeddingError) {
            guard case .directory(let directory) = context.configuration.id,
                let modules = try SentenceTransformersModules(directory: directory)
            else { return }
            let denseCount = try modules.denseCount()
            guard denseCount == 0 || denseCount == appliedDenseCount(context.model) else {
                throw SentenceTransformersModules.unappliedDense(denseCount)
            }
        }

        /// Returns the number of tokens at the start of each input that belong to a prefix.
        ///
        /// Sentence Transformers counts the tokens of the prompt alone.
        /// The count includes the start token, such as BERT's `[CLS]`,
        /// and not the special token that the tokenizer puts at the end, such as `[SEP]`.
        ///
        /// - Throws: ``EmbeddingError/Kind/unavailable``
        ///   if the tokens don't show which of them the tokenizer added.
        static func promptTokenCount(
            _ prefix: String,
            limit: Int,
            tokenizer: any MLXLMCommon.Tokenizer
        ) throws(EmbeddingError) -> Int {
            let plain = tokenizer.encode(text: prefix, addSpecialTokens: false)
            let all = tokenizer.encode(text: prefix, addSpecialTokens: true)
            guard !plain.isEmpty,
                let start = (0 ... max(all.count - plain.count, 0)).first(where: {
                    all.dropFirst($0).starts(with: plain)
                })
            else {
                throw .unavailable(
                    "The model leaves the prefix out of the pooling, and the prefix's tokens can't be counted."
                )
            }
            let hasFinalToken = all.count > start + plain.count
            return min(all.count, limit) - (hasFinalToken ? 1 : 0)
        }

        /// Returns the model's `1_Pooling/config.json`, or `nil` if the model doesn't have that file.
        ///
        /// `MLXEmbedders` ignores a file that it can't read,
        /// such as one in the newer of the two formats that Sentence Transformers writes,
        /// so this function reads the file itself.
        ///
        /// - Throws: ``EmbeddingError/Kind/unavailable`` if the file can't be read.
        private static func poolingFile(
            for context: EmbedderModelContext
        ) throws(EmbeddingError) -> SentenceTransformersPooling? {
            guard case .directory(let directory) = context.configuration.id else { return nil }
            let file = directory.appendingPathComponent("1_Pooling/config.json")
            guard FileManager.default.fileExists(atPath: file.path) else { return nil }
            do {
                let decoder = JSONDecoder()
                decoder.allowsJSON5 = true
                return try decoder.decode(SentenceTransformersPooling.self, from: Data(contentsOf: file))
            } catch {
                throw .unavailable("The model's 1_Pooling/config.json can't be read: \(error)")
            }
        }

        /// Pools hidden states of shape `[batch, length, dimension]` into `[batch, dimension]`.
        ///
        /// `MLXEmbedders.Pooling` uses a BERT model's pooler output for CLS pooling,
        /// which applies a dense layer and `tanh` to the first token.
        /// Sentence Transformers uses the first token's hidden state,
        /// so this function does the same.
        ///
        /// - Parameter excludedCount: The number of tokens at the start of each text to leave out,
        ///   which must be less than the number of tokens in every text.
        /// - Throws: ``EmbeddingError/Kind/unavailable`` if `strategy` doesn't name a pooling method.
        ///   A guess would return a vector that has the right size and is wrong.
        static func pool(
            _ hidden: MLXArray,
            mask: MLXArray,
            strategy: Pooling.Strategy,
            excluding excludedCount: Int = 0
        ) throws(EmbeddingError) -> MLXArray {
            // Padding is at the end, so the excluded tokens are the same columns of every row.
            let hidden = hidden[0..., excludedCount..., 0...]
            let mask = mask[0..., excludedCount...]
            let weights = mask.asType(hidden.dtype).expandedDimensions(axes: [-1])
            switch strategy {
            case .mean:
                return sum(hidden * weights, axis: 1) / sum(weights, axis: 1)
            case .max:
                // Padding must never win, so give it the lowest value.
                let masked = which(weights .> 0, hidden, MLXArray(-Float.greatestFiniteMagnitude))
                return MLX.max(masked, axis: 1)
            case .last:
                let counts = sum(mask.asType(.int32), axis: -1)
                let indices = MLX.maximum(counts - 1, 0).expandedDimensions(axes: [1, 2])
                return takeAlong(hidden, indices, axis: 1).squeezed(axis: 1)
            case .cls:
                return hidden[0..., 0, 0...]
            case .first:
                // `MLXEmbedders` uses this strategy for a file that enables no mode that it knows.
                throw .unavailable(
                    "The model's 1_Pooling/config.json doesn't enable CLS, mean, max, or last-token pooling."
                )
            case .none:
                throw .unavailable(
                    "The model's pooling method is unknown: "
                        + "its files have no 1_Pooling/config.json that can be read, "
                        + "and its architecture doesn't pool each text into one vector."
                )
            }
        }
    }

    /// The `1_Pooling/config.json` that Sentence Transformers writes, in either of its formats.
    private struct SentenceTransformersPooling: Decodable {
        /// The names of the pooling modes, as the newer format writes them.
        let modes: [String]

        /// Whether the pooling includes the tokens of the prompt, which this package calls a prefix.
        let includesPrompt: Bool

        private struct Key: CodingKey {
            let stringValue: String
            var intValue: Int? { nil }

            init(stringValue: String) { self.stringValue = stringValue }
            init?(intValue: Int) { nil }
        }

        init(from decoder: any Swift.Decoder) throws {
            let container = try decoder.container(keyedBy: Key.self)
            includesPrompt =
                try container.decodeIfPresent(Bool.self, forKey: Key(stringValue: "include_prompt")) ?? true
            let mode = Key(stringValue: "pooling_mode")
            if container.contains(mode) {
                // The value is one name, or a list of names whose results are joined.
                if let name = try? container.decode(String.self, forKey: mode) {
                    modes = [name]
                } else {
                    modes = try container.decode([String].self, forKey: mode)
                }
                return
            }
            // The older format has one flag for each mode, such as `pooling_mode_cls_token`.
            let prefix = "pooling_mode_"
            let names = ["cls_token": "cls", "mean_tokens": "mean", "max_tokens": "max"]
            let enabled = try container.allKeys
                .filter { try $0.stringValue.hasPrefix(prefix) && container.decode(Bool.self, forKey: $0) }
                .map { String($0.stringValue.dropFirst(prefix.count)) }
                .map { names[$0] ?? $0 }
                .sorted()
            // Sentence Transformers uses the mean if a file names no mode.
            modes = enabled.isEmpty ? ["mean"] : enabled
        }

        /// Returns the strategy that the file names.
        ///
        /// - Throws: ``EmbeddingError/Kind/unavailable``
        ///   if the file names pooling that the engine doesn't apply.
        func strategy() throws(EmbeddingError) -> Pooling.Strategy {
            switch modes {
            case ["cls"]: return .cls
            case ["mean"]: return .mean
            case ["max"]: return .max
            case ["lasttoken"]: return .last
            default:
                throw .unavailable(
                    "The model's 1_Pooling/config.json names \(modes.joined(separator: ", ")), "
                        + "and this package applies one of cls, mean, max, or lasttoken."
                )
            }
        }
    }

    /// The `modules.json` that Sentence Transformers writes,
    /// which lists the modules that make a vector from a text, in order.
    private struct SentenceTransformersModules {
        private struct Module: Decodable {
            let type: String
        }

        private let modules: [Module]

        /// Reads the file, or returns `nil` if the directory doesn't have it.
        ///
        /// - Throws: ``EmbeddingError/Kind/unavailable`` if the file can't be read.
        init?(directory: URL) throws(EmbeddingError) {
            let file = directory.appendingPathComponent("modules.json")
            guard FileManager.default.fileExists(atPath: file.path) else { return nil }
            do {
                let decoder = JSONDecoder()
                decoder.allowsJSON5 = true
                modules = try decoder.decode([Module].self, from: Data(contentsOf: file))
            } catch {
                throw .unavailable("The model's modules.json can't be read: \(error)")
            }
        }

        /// Returns the number of dense layers, which only some models apply.
        ///
        /// A type is the path of a Python class.
        /// Versions of Sentence Transformers write different paths for one class,
        /// such as `sentence_transformers.models.Pooling`
        /// and `sentence_transformers.sentence_transformer.modules.pooling.Pooling`,
        /// so this function compares the package and the class.
        /// A class with the same name in another package can do something else.
        ///
        /// - Throws: ``EmbeddingError/Kind/unavailable`` for any other type.
        ///   An unknown module can change the vector,
        ///   and a vector without that change has the right size and is wrong.
        func denseCount() throws(EmbeddingError) -> Int {
            var count = 0
            for type in modules.map(\.type) {
                let path = type.split(separator: ".")
                switch path.first == "sentence_transformers" ? path.last : nil {
                case "Transformer", "Pooling", "Normalize":
                    // The engine runs the model, pools its output, and normalizes each vector.
                    break
                case "Dropout":
                    // Dropout changes values only during training.
                    break
                case "Dense":
                    count += 1
                default:
                    throw .unavailable(
                        "The model's modules.json lists \(type), which this package doesn't apply, "
                            + "so the model's vectors could be wrong."
                    )
                }
            }
            return count
        }

        /// The error for a model that has dense layers and doesn't apply them.
        static func unappliedDense(_ count: Int) -> EmbeddingError {
            .unavailable(
                "The model's modules.json lists a Dense layer after the pooling (\(count) in total), "
                    + "which this package doesn't apply to this model, so the model's vectors would be wrong."
            )
        }
    }

    /// The loaders of every model in this process, by the key of the files that they load.
    ///
    /// The registry keeps each loader for as long as the process runs,
    /// so that every model with a key shares one loader,
    /// and removing weights from the cache unloads a loader rather than forgetting it.
    private enum LoaderRegistry {
        static let loaders = Locked<[ModelLoaderKey: ModelLoader<EmbedderModelContainer>]>([:])

        /// Returns the loader for a key, and creates it with `load` if there is none.
        static func loader(
            for key: ModelLoaderKey,
            load: @escaping @Sendable () async throws -> EmbedderModelContainer
        ) -> ModelLoader<EmbedderModelContainer> {
            loaders.withLock { loaders in
                if let loader = loaders[key] { return loader }
                let loader = ModelLoader(load: load)
                loaders[key] = loader
                return loader
            }
        }

        /// Unloads every loader, which every model that holds one observes.
        static func unloadAll() {
            let all = loaders.withLock { Array($0.values) }
            for loader in all {
                loader.unload()
            }
        }
    }

    /// Applies MLX's cache limit for the models that are loading or embedding now.
    ///
    /// Each load, and each call that loads or embeds, marks a scope active, with its model's configuration,
    /// and marks it idle when it ends.
    /// While any scope is active, the limit is the largest active limit of the active scopes;
    /// otherwise it's the largest idle limit of every configuration seen so far.
    /// The manager sets the limit while it holds its lock,
    /// so overlapping calls apply their limits in the order that they change the scopes.
    ///
    /// Setting a limit starts MLX's Metal device,
    /// so the manager doesn't touch MLX until the first scope starts.
    final class GPUMemoryManager: Sendable {
        static let shared = GPUMemoryManager()

        private struct State {
            var knownConfigurations: Set<MLXEmbeddingModel.GPUMemoryConfiguration> = []
            var activeScopes: [UInt64: MLXEmbeddingModel.GPUMemoryConfiguration] = [:]
            var nextScope: UInt64 = 0
            /// The limit that the manager set last, if it has started MLX's device.
            var appliedLimit: Int?

            mutating func apply(_ limit: Int) {
                MLX.Memory.cacheLimit = limit
                appliedLimit = limit
            }

            var activeLimit: Int {
                activeScopes.values.map(\.activeCacheLimit).max() ?? idleLimit
            }

            var idlePolicy: MLXEmbeddingModel.GPUMemoryConfiguration {
                knownConfigurations.max { $0.idleCacheLimit < $1.idleCacheLimit } ?? .automatic
            }

            var idleLimit: Int { idlePolicy.idleCacheLimit }
        }

        private let state = Locked(State())

        /// The limit that the manager set last, or `nil` if it hasn't started MLX's device.
        var appliedLimit: Int? { state.withLock { $0.appliedLimit } }

        /// The number of calls with `configuration` that are loading or embedding now.
        func activeScopeCount(for configuration: MLXEmbeddingModel.GPUMemoryConfiguration) -> Int {
            state.withLock { $0.activeScopes.values.filter { $0 == configuration }.count }
        }

        func markActive(_ configuration: MLXEmbeddingModel.GPUMemoryConfiguration) -> UInt64 {
            state.withLock { state in
                state.knownConfigurations.insert(configuration)
                state.nextScope &+= 1
                let scope = state.nextScope
                state.activeScopes[scope] = configuration
                state.apply(state.activeLimit)
                return scope
            }
        }

        func markIdle(scope: UInt64) {
            state.withLock { state in
                state.activeScopes[scope] = nil
                state.apply(state.activeScopes.isEmpty ? state.idleLimit : state.activeLimit)
            }
        }

        /// Applies the idle limit, and clears the cache if the idle policy says to,
        /// when no scope is active and MLX has started.
        func evictIfSafe() {
            state.withLock { state in
                guard state.appliedLimit != nil, state.activeScopes.isEmpty else { return }
                state.apply(state.idleLimit)
                if state.idlePolicy.clearCacheOnEviction {
                    MLX.Memory.clearCache()
                }
            }
        }
    }
#endif
