#if MLX
    import Foundation
    import MLX
    import MLXEmbedders
    import MLXLMCommon
    import Testing

    @testable import AnyEmbeddingModel

    /// A tokenizer that makes one token from each byte, and can add a token at each end.
    private struct ByteTokenizer: MLXLMCommon.Tokenizer {
        var startToken: Int? = nil
        var endToken: Int? = nil
        let bosToken: String? = nil
        let eosToken: String? = nil
        let unknownToken: String? = nil

        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            let tokens = text.utf8.map { Int($0) % 30 + 1 }
            guard addSpecialTokens else { return tokens }
            return [startToken].compactMap { $0 } + tokens + [endToken].compactMap { $0 }
        }

        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { nil }
        func convertIdToToken(_ id: Int) -> String? { nil }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] { [] }
    }

    /// These tests run small arrays and small models with random weights,
    /// so they need MLX's Metal library but no download.
    @Suite("MLX pooling", .serialized, .needsMetalLibrary)
    struct MLXPoolingTests {
        private let texts = ["a longer text", "short"]

        private func decode<Configuration: Decodable>(_ json: String) throws -> Configuration {
            try JSONDecoder().decode(Configuration.self, from: Data(json.utf8))
        }

        private func bert() throws -> BertModel {
            BertModel(
                try decode(
                    """
                    {"model_type": "bert", "vocab_size": 32, "hidden_size": 8, "num_attention_heads": 2,
                     "intermediate_size": 16, "num_hidden_layers": 1, "max_position_embeddings": 32}
                    """
                )
            )
        }

        /// Returns a small EmbeddingGemma model, whose projection head comes from its weights.
        private func embeddingGemma(hasProjection: Bool) throws -> EmbeddingGemma {
            let model = EmbeddingGemma(
                try decode(
                    """
                    {"model_type": "gemma3_text", "vocab_size": 32, "hidden_size": 8, "num_hidden_layers": 1,
                     "intermediate_size": 16, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
                     "query_pre_attn_scalar": 4, "use_bidirectional_attention": true}
                    """
                )
            )
            if hasProjection {
                _ = model.sanitize(weights: ["dense.0.weight": MLXArray.zeros([16, 8])])
            }
            return model
        }

        private func embeddingGemma2() throws -> EmbeddingGemma2 {
            EmbeddingGemma2(
                try decode(
                    """
                    {"model_type": "embedding_gemma2_text", "vocab_size": 32, "hidden_size": 8,
                     "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
                     "intermediate_size": 16, "hidden_size_per_layer_input": 4, "embedding_dim": 8,
                     "rms_norm_eps": 1e-6, "sliding_window": 8, "layer_types": ["full_attention"],
                     "rope_parameters": {"full_attention": {"rope_theta": 10000}}}
                    """
                )
            )
        }

        /// Returns the vectors of `model`, loaded from a directory with the text of `files`.
        ///
        /// - Parameter strategy: The strategy that `MLXEmbedders` chose for the files.
        private func vectors(
            _ model: any MLXEmbedders.EmbeddingModel,
            strategy: Pooling.Strategy,
            files: [String: String] = [:],
            prefix: String = "",
            tokenizer: ByteTokenizer = ByteTokenizer(),
            maximumTokenCount: Int = 32
        ) throws -> [[Float]] {
            let manager = FileManager.default
            let directory = manager.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            defer { try? manager.removeItem(at: directory) }
            for (path, text) in files {
                let file = directory.appendingPathComponent(path)
                try manager.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
                try Data(text.utf8).write(to: file)
            }
            let context = EmbedderModelContext(
                configuration: ModelConfiguration(directory: directory),
                model: model,
                tokenizer: tokenizer,
                pooling: Pooling(strategy: strategy)
            )
            return try MLXEmbeddingModel.run(
                texts.map { prefix + $0 },
                prefix: prefix,
                maximumTokenCount: maximumTokenCount,
                context: context
            )
        }

        /// Runs the model on one text, without padding.
        private func output(
            _ model: any MLXEmbedders.EmbeddingModel,
            _ text: String,
            tokenizer: ByteTokenizer = ByteTokenizer()
        ) -> EmbeddingModelOutput {
            let tokens = tokenizer.encode(text: text, addSpecialTokens: true)
            let ids = MLXArray(tokens.map(Int32.init), [1, tokens.count])
            return model(
                ids,
                positionIds: nil,
                tokenTypeIds: MLXArray.zeros(like: ids),
                attentionMask: MLXArray.ones(like: ids)
            )
        }

        private func expectClose(_ actual: [Float], _ expected: MLXArray, _ comment: Comment) {
            let expected = expected.asType(.float32).asArray(Float.self)
            #expect(actual.count == expected.count, comment)
            #expect(zip(actual, expected).allSatisfy { abs($0 - $1) < 1e-3 }, comment)
        }

        @Test("Each supported strategy pools the hidden states and ignores padding")
        func strategies() throws {
            // The third token of the first text is padding.
            let hidden = MLXArray([1, 8, 3, 2, 90, 90, 1, 2, 3, 4, 8, 0] as [Float], [2, 3, 2])
            let mask = MLXArray([1, 1, 0, 1, 1, 1] as [Int32], [2, 3])
            let expected: [(Pooling.Strategy, [Float])] = [
                (.cls, [1, 8, 1, 2]),
                (.mean, [2, 5, 4, 2]),
                (.max, [3, 8, 8, 4]),
                (.last, [3, 2, 8, 0]),
            ]
            for (strategy, values) in expected {
                let pooled = try MLXEmbeddingModel.pool(hidden, mask: mask, strategy: strategy)
                #expect(pooled.asArray(Float.self) == values, "\(strategy)")
            }
        }

        @Test("A strategy that doesn't name a pooling method is an error", arguments: [Pooling.Strategy.none, .first])
        func unknownStrategy(strategy: Pooling.Strategy) throws {
            let hidden = MLXArray([1, 8, 3, 2] as [Float], [1, 2, 2])
            let mask = MLXArray([1, 1] as [Int32], [1, 2])
            let error = #expect(throws: EmbeddingError.self) {
                try MLXEmbeddingModel.pool(hidden, mask: mask, strategy: strategy)
            }
            #expect(error?.kind == .unavailable)
            #expect(error?.message?.contains("1_Pooling/config.json") == true)
        }

        @Test("A model without a pooling configuration fails instead of using the first token")
        func missingConfiguration() throws {
            // BERT has pooled output, but it isn't a sentence embedding.
            for model in [try bert(), try embeddingGemma(hasProjection: false)] as [any MLXEmbedders.EmbeddingModel] {
                let error = #expect(throws: EmbeddingError.self) { try vectors(model, strategy: .none) }
                #expect(error?.kind == .unavailable)
            }
        }

        /// `MLXEmbedders` can't read the newer format,
        /// so it chooses no strategy for BERT and the last token for Qwen3.
        @Test(
            "A pooling file applies in both formats, whatever MLXEmbedders chose",
            arguments: [
                (#"{"embedding_dimension": 8, "pooling_mode": "cls", "include_prompt": true}"#, Pooling.Strategy.cls),
                (#"{"embedding_dimension": 8, "pooling_mode": "mean"}"#, .mean),
                (#"{"embedding_dimension": 8, "pooling_mode": ["max"]}"#, .max),
                (#"{"embedding_dimension": 8, "pooling_mode": "lasttoken"}"#, .last),
                (#"{"word_embedding_dimension": 8, "pooling_mode_cls_token": true}"#, .cls),
                (#"{"pooling_mode_cls_token": false, "pooling_mode_mean_tokens": true}"#, .mean),
                (#"{"word_embedding_dimension": 8, "pooling_mode_cls_token": false}"#, .mean),
                (#"{"word_embedding_dimension": 8, "pooling_mode_max_tokens": true}"#, .max),
                (#"{"word_embedding_dimension": 8, "pooling_mode_lasttoken": true}"#, .last),
            ],
            [Pooling.Strategy.none, .last]
        )
        func poolingFile(file: (json: String, expected: Pooling.Strategy), chosen: Pooling.Strategy) throws {
            let model = try bert()
            let actual = try vectors(model, strategy: chosen, files: ["1_Pooling/config.json": file.json])
            let expected = try vectors(model, strategy: file.expected)
            #expect(actual == expected)
        }

        @Test(
            "A pooling file that the package can't apply is an error, even if the architecture has a default",
            arguments: [
                #"{"embedding_dimension": 8, "pooling_mode": "weightedmean"}"#,
                #"{"embedding_dimension": 8, "pooling_mode": ["cls", "mean"]}"#,
                #"{"word_embedding_dimension": 8, "pooling_mode_mean_sqrt_len_tokens": true}"#,
                #"{"word_embedding_dimension": 8, "pooling_mode_cls_token": true, "pooling_mode_mean_tokens": true}"#,
                "not JSON",
            ]
        )
        func unsupportedPoolingFile(json: String) throws {
            let model = try bert()
            let error = #expect(throws: EmbeddingError.self) {
                try vectors(model, strategy: .last, files: ["1_Pooling/config.json": json])
            }
            #expect(error?.kind == .unavailable)
            #expect(error?.message?.contains("1_Pooling/config.json") == true)
        }

        @Test("Each supported strategy leaves the excluded tokens and padding out")
        func strategiesWithoutPrompt() throws {
            // The first token of each text is excluded, and the last token of the first text is padding.
            let hidden = MLXArray(
                [70, 70, 1, 8, 3, 2, 90, 90, 80, 80, 1, 2, 3, 4, 8, 0] as [Float],
                [2, 4, 2]
            )
            let mask = MLXArray([1, 1, 1, 0, 1, 1, 1, 1] as [Int32], [2, 4])
            let expected: [(Pooling.Strategy, [Float])] = [
                (.cls, [1, 8, 1, 2]),
                (.mean, [2, 5, 4, 2]),
                (.max, [3, 8, 8, 4]),
                (.last, [3, 2, 8, 0]),
            ]
            for (strategy, values) in expected {
                let pooled = try MLXEmbeddingModel.pool(hidden, mask: mask, strategy: strategy, excluding: 1)
                #expect(pooled.asArray(Float.self) == values, "\(strategy)")
            }
        }

        @Test("A prompt's tokens include the start token and not the end token")
        func promptTokenCount() throws {
            let cases: [(ByteTokenizer, limit: Int, count: Int)] = [
                (ByteTokenizer(), 32, 3),
                (ByteTokenizer(startToken: 31), 32, 4),
                (ByteTokenizer(endToken: 31), 32, 3),
                (ByteTokenizer(startToken: 31, endToken: 31), 32, 4),
                (ByteTokenizer(startToken: 31, endToken: 31), 4, 3),
            ]
            for (tokenizer, limit, count) in cases {
                let actual = try MLXEmbeddingModel.promptTokenCount("q: ", limit: limit, tokenizer: tokenizer)
                #expect(actual == count, "\(tokenizer), limit \(limit)")
            }
        }

        private func file(includesPrompt: Bool) -> [String: String] {
            [
                "1_Pooling/config.json":
                    #"{"embedding_dimension": 8, "pooling_mode": "mean", "include_prompt": \#(includesPrompt)}"#
            ]
        }

        @Test("The prefix is pooled only if the file includes the prompt", arguments: [true, false])
        func includePrompt(includesPrompt: Bool) throws {
            let model = try bert()
            let tokenizer = ByteTokenizer(startToken: 31, endToken: 31)
            let actual = try vectors(
                model,
                strategy: .mean,
                files: file(includesPrompt: includesPrompt),
                prefix: "q: ",
                tokenizer: tokenizer
            )
            for (text, vector) in zip(texts, actual) {
                let hidden = try #require(output(model, "q: " + text, tokenizer: tokenizer).hiddenStates)
                let pooled = hidden[0, (includesPrompt ? 0 : 4)...]
                expectClose(vector, pooled.mean(axis: 0), "\(text)")
            }
        }

        @Test("Without a prefix, a file that leaves the prompt out changes nothing")
        func excludedPromptWithoutPrefix() throws {
            let model = try bert()
            let actual = try vectors(model, strategy: .mean, files: file(includesPrompt: false))
            #expect(try vectors(model, strategy: .mean) == actual)
        }

        @Test("A prompt that can't be left out of the pooling is an error")
        func promptThatCannotBeExcluded() throws {
            let files = file(includesPrompt: false)
            // The model pools the whole text itself.
            let gemma = try embeddingGemma(hasProjection: true)
            let pooledByModel = #expect(throws: EmbeddingError.self) {
                try vectors(gemma, strategy: .mean, files: files, prefix: "q: ")
            }
            #expect(pooledByModel?.kind == .unavailable)
            _ = try vectors(gemma, strategy: .mean, files: files)

            // The prefix fills the limit.
            let model = try bert()
            let noTokens = #expect(throws: EmbeddingError.self) {
                try vectors(model, strategy: .mean, files: files, prefix: "query: ", maximumTokenCount: 4)
            }
            #expect(noTokens?.kind == .unavailable)
        }

        @Test("BERT's CLS pooling uses the hidden state and not the pooler's output")
        func bertCLS() throws {
            let model = try bert()
            for (text, vector) in zip(texts, try vectors(model, strategy: .cls)) {
                let hidden = try #require(output(model, text).hiddenStates)
                expectClose(vector, hidden[0, 0], "\(text)")
            }
        }

        @Test("EmbeddingGemma's vectors pass through its projection head", arguments: [Pooling.Strategy.none, .mean])
        func embeddingGemmaProjection(strategy: Pooling.Strategy) throws {
            let model = try embeddingGemma(hasProjection: true)
            for (text, vector) in zip(texts, try vectors(model, strategy: strategy)) {
                let pooled = try #require(output(model, text).pooledOutput)
                expectClose(vector, pooled[0], "\(text)")
            }
        }

        @Test("A Gemma model without a projection head uses its pooling configuration")
        func gemmaWithoutProjection() throws {
            let model = try embeddingGemma(hasProjection: false)
            for (text, vector) in zip(texts, try vectors(model, strategy: .mean)) {
                let hidden = try #require(output(model, text).hiddenStates)
                expectClose(vector, hidden[0].mean(axis: 0), "\(text)")
            }
        }

        @Test(
            "A loaded model applies the dense layers that modules.json lists, or it is an error",
            arguments: [(0, true), (1, false), (2, true), (3, false)]
        )
        func denseLayers(count: Int, isApplied: Bool) async throws {
            let modules = ["Transformer", "Pooling"] + Array(repeating: "Dense", count: count) + ["Normalize"]
            try await withModelDirectory(["modules.json": modulesJSON(modules)]) { directory in
                func check(_ model: any MLXEmbedders.EmbeddingModel) throws {
                    try MLXEmbeddingModel.checkModules(
                        of: EmbedderModelContext(
                            configuration: ModelConfiguration(directory: directory),
                            model: model,
                            tokenizer: ByteTokenizer(),
                            pooling: Pooling(strategy: .mean)
                        )
                    )
                }
                let gemma = try embeddingGemma(hasProjection: true)
                if isApplied {
                    try check(gemma)
                } else {
                    let error = #expect(throws: EmbeddingError.self) { try check(gemma) }
                    #expect(error?.kind == .unavailable)
                }
                // These models have no projection head, so they apply no dense layer.
                for model in [try bert(), try embeddingGemma(hasProjection: false)]
                    as [any MLXEmbedders.EmbeddingModel]
                {
                    if count == 0 {
                        try check(model)
                    } else {
                        let error = #expect(throws: EmbeddingError.self) { try check(model) }
                        #expect(error?.kind == .unavailable)
                        #expect(error?.message?.contains("Dense") == true)
                    }
                }
            }
        }

        @Test("EmbeddingGemma 2 returns the vectors that the model pools")
        func embeddingGemma2Vectors() throws {
            let model = try embeddingGemma2()
            for (text, vector) in zip(texts, try vectors(model, strategy: .none)) {
                let pooled = try #require(output(model, text).pooledOutput)
                expectClose(vector, pooled[0], "\(text)")
            }
        }
    }
#endif
