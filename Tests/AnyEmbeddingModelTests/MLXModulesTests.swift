#if MLX
    import Foundation
    import HuggingFace
    import MLXLMCommon
    import Testing

    @testable import AnyEmbeddingModel

    /// Returns the text of a `modules.json` that lists classes of Sentence Transformers.
    func modulesJSON(_ names: [String]) -> String {
        let modules = names.map { #"{"idx": 0, "path": "", "type": "sentence_transformers.models.\#($0)"}"# }
        return "[\(modules.joined(separator: ", "))]"
    }

    /// Runs `body` with a temporary directory that has the text of `files`.
    func withModelDirectory(_ files: [String: String], _ body: (URL) async throws -> Void) async throws {
        let manager = FileManager.default
        let directory = manager.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try manager.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? manager.removeItem(at: directory) }
        for (name, text) in files {
            try Data(text.utf8).write(to: directory.appendingPathComponent(name))
        }
        try await body(directory)
    }

    /// A downloader whose files are in a directory, or that has no connection.
    private struct StubDownloader: Downloader {
        let directory: URL?
        let patterns = TestLock<[[String]]>([])

        func download(
            id: String,
            revision: String?,
            matching patterns: [String],
            useLatest: Bool,
            progressHandler: @Sendable @escaping (Progress) -> Void
        ) async throws -> URL {
            self.patterns.withLock { $0.append(patterns) }
            guard let directory else { throw URLError(.notConnectedToInternet) }
            return directory
        }
    }

    /// These tests load no weights.
    @Suite("MLX modules")
    struct MLXModulesTests {
        private let bert = #"{"model_type": "bert"}"#
        private let gemma = #"{"model_type": "gemma3_text"}"#

        private func check(_ files: [String: String]) async throws {
            try await withModelDirectory(files) { try MLXEmbeddingModel.checkModules(in: $0) }
        }

        @Test("A model whose modules the engine applies passes the check")
        func appliedModules() async throws {
            try await check(["config.json": bert])
            try await check(["config.json": bert, "modules.json": "[]"])
            try await check([
                "config.json": bert,
                "modules.json": modulesJSON(["Transformer", "Pooling", "Dropout", "Normalize"]),
            ])
            // The paths that newer versions of Sentence Transformers write.
            try await check([
                "config.json": bert,
                "modules.json": """
                [{"idx": 0, "type": "sentence_transformers.base.modules.transformer.Transformer"},
                 {"idx": 1, "type": "sentence_transformers.sentence_transformer.modules.pooling.Pooling"},
                 {"idx": 2, "type": "sentence_transformers.base.modules.normalize.Normalize"}]
                """,
            ])
        }

        @Test("A dense layer is an error, except for an architecture that can apply it")
        func denseLayer() async throws {
            let modules = modulesJSON(["Transformer", "Pooling", "Dense", "Dense", "Normalize"])
            let error = await #expect(throws: EmbeddingError.self) {
                try await check(["config.json": bert, "modules.json": modules])
            }
            #expect(error?.kind == .unavailable)
            #expect(error?.message?.contains("modules.json lists a Dense layer") == true)
            try await check(["config.json": gemma, "modules.json": modules])
        }

        @Test(
            "A module that the package doesn't know is an error that names it",
            arguments: [
                "sentence_transformers.models.LayerNorm",
                "sentence_transformers.sparse_encoder.models.SpladePooling",
                "pylate.models.Dense.Dense",
                "custom_st.Transformer",
                "Pooling",
                "",
            ]
        )
        func unknownModule(type: String) async throws {
            for configuration in [bert, gemma] {
                let error = await #expect(throws: EmbeddingError.self) {
                    try await check(["config.json": configuration, "modules.json": #"[{"type": "\#(type)"}]"#])
                }
                #expect(error?.kind == .unavailable)
                #expect(error?.message?.contains("modules.json lists \(type)") == true)
            }
        }

        @Test("A file that can't be read is an error", arguments: ["not JSON", "{}", #"[{"idx": 0}]"#])
        func unreadableFile(json: String) async throws {
            let error = await #expect(throws: EmbeddingError.self) {
                try await check(["config.json": bert, "modules.json": json])
            }
            #expect(error?.kind == .unavailable)
            #expect(error?.message?.contains("modules.json can't be read") == true)
        }

        @Test("The check of a Hub model downloads only the two files that it reads")
        func downloadedFiles() async throws {
            let files = ["config.json": bert, "modules.json": modulesJSON(["Transformer", "Pooling", "Dense"])]
            try await withModelDirectory(files) { directory in
                let downloader = StubDownloader(directory: directory)
                let error = await #expect(throws: EmbeddingError.self) {
                    try await MLXEmbeddingModel.checkModules(of: "org/model", revision: "main", from: downloader)
                }
                #expect(error?.kind == .unavailable)
                #expect(downloader.patterns.withLock { $0 } == [["modules.json", "config.json"]])
            }
        }

        @Test("The check of a Hub model ignores a missing file and a failed download")
        func offlineHubModel() async throws {
            let offline = StubDownloader(directory: nil)
            try await MLXEmbeddingModel.checkModules(of: "org/model", revision: "main", from: offline)
            try await withModelDirectory(["config.json": bert]) { directory in
                let downloader = StubDownloader(directory: directory)
                try await MLXEmbeddingModel.checkModules(of: "org/model", revision: "main", from: downloader)
            }
        }

        /// The cache has no weights, so a load that didn't check the modules first would fail for another reason.
        @Test("A Hub model with a dense layer fails before its weights are needed", .needsMetalLibrary)
        func hubModel() async throws {
            let manager = FileManager.default
            let cache = manager.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            defer { try? manager.removeItem(at: cache) }
            let commit = String(repeating: "d", count: 40)
            let snapshot = cache.appendingPathComponent("models--org--dense/snapshots/\(commit)")
            try manager.createDirectory(at: snapshot, withIntermediateDirectories: true)
            try Data(bert.utf8).write(to: snapshot.appendingPathComponent("config.json"))
            try Data(modulesJSON(["Transformer", "Pooling", "Dense"]).utf8)
                .write(to: snapshot.appendingPathComponent("modules.json"))

            // Nothing listens on this port, so the client uses its cache.
            let hub = HubClient(host: URL(string: "http://127.0.0.1:9")!, cache: HubCache(cacheDirectory: cache))
            let model = try MLXEmbeddingModel(modelId: "org/dense", commit: commit, dimension: 3, hub: hub)
            try await removingFromCache(model) {
                let error = await #expect(throws: EmbeddingError.self) { try await model.prewarm() }
                #expect(error?.kind == .unavailable)
                #expect(error?.message?.contains("Dense") == true)
            }
        }

        @Test("A local model with a dense layer fails to load, with the reason", .needsMetalLibrary)
        func localModel() async throws {
            let files = ["config.json": bert, "modules.json": modulesJSON(["Transformer", "Pooling", "Dense"])]
            try await withModelDirectory(files) { directory in
                let model = MLXEmbeddingModel(directory: directory, name: "m", version: "1", dimension: 3)
                try await removingFromCache(model) {
                    let error = await #expect(throws: EmbeddingError.self) { try await model.prewarm() }
                    #expect(error?.kind == .unavailable)
                    guard case .unavailable(.failedToLoad(let reason)) = model.availability else {
                        Issue.record("The failed load wasn't reported: \(model.availability)")
                        return
                    }
                    #expect(reason.contains("Dense"))
                }
            }
        }
    }
#endif
