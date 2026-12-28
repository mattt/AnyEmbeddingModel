#if canImport(Network)
    import Foundation
    import HTTPTypes
    import HTTPTypesFoundation
    import Testing

    @testable import AnyEmbeddingModel

    /// A URL cache can keep a request's headers and body in files, without encryption,
    /// so a model's key and texts must not reach one.
    @Suite("URL cache", .serialized, .timeLimit(.minutes(1)))
    struct URLCacheTests {
        @Test func theDefaultSessionHasNoCache() {
            // With the `AsyncHTTPClient` trait, the default transport isn't a URL session.
            if let session = makeDefaultTransport() as? URLSession {
                #expect(session.configuration.urlCache == nil)
            }
            #expect(URLSession.makeWithoutCache().configuration.urlCache == nil)
        }

        /// A URL cache with files in a temporary directory.
        private final class TemporaryCache {
            let directory = FileManager.default.temporaryDirectory
                .appendingPathComponent("URLCacheTests-\(UUID().uuidString)")
            let cache: URLCache

            init() throws {
                try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
                cache = URLCache(memoryCapacity: 1_000_000, diskCapacity: 10_000_000, directory: directory)
            }

            deinit { try? FileManager.default.removeItem(at: directory) }

            func makeSession(protocolClasses: [AnyClass] = []) -> URLSession {
                let configuration = URLSessionConfiguration.default
                configuration.urlCache = cache
                configuration.protocolClasses = protocolClasses + (configuration.protocolClasses ?? [])
                return URLSession(configuration: configuration)
            }

            /// Returns every byte in the cache's files,
            /// once a plain request that was sent last is in them.
            func contents() async throws -> Data {
                #expect(cache.currentMemoryUsage == 0, "The cache has a response in memory.")
                let server = try MockEmbeddingServer(behavior: .vectors(dimension: 3))
                let url = try await server.start()
                defer { server.stop() }
                let marker = "control-\(UUID().uuidString)"
                var request = URLRequest(url: url)
                request.setValue(marker, forHTTPHeaderField: "Authorization")
                _ = try await makeSession().data(for: request)
                var contents = Data()
                // The suite's time limit ends this wait if the request never gets there.
                while contents.range(of: Data(marker.utf8)) == nil {
                    try await Task.sleep(for: .milliseconds(20))
                    contents = files()
                }
                // The database can move an entry from one file to another during a read,
                // so a second read has what the first one missed.
                return contents + files()
            }

            private func files() -> Data {
                let files = FileManager.default.enumerator(at: directory, includingPropertiesForKeys: nil)
                var contents = Data()
                while let file = files?.nextObject() as? URL {
                    // A directory has no contents, and the cache can remove a file at any time.
                    if let data = try? Data(contentsOf: file) { contents.append(data) }
                }
                return contents
            }
        }

        /// What a server answers a request with, in the end.
        enum Reply: CaseIterable {
            case reply, error, stream

            var behavior: MockEmbeddingServer.Behavior {
                switch self {
                case .reply: .vectors(dimension: 3)
                case .error: .text(status: 404, body: "reply")
                case .stream: .stream(data: "reply")
                }
            }
        }

        /// A redirect that a URL cache stores together with its request.
        struct PermanentRedirect: CustomTestStringConvertible {
            let status: Int
            let toAnotherOrigin: Bool

            var testDescription: String { "\(status) to \(toAnotherOrigin ? "another" : "the same") origin" }

            static let all = [301, 308].flatMap { status in
                [false, true].map { PermanentRedirect(status: status, toAnotherOrigin: $0) }
            }
        }

        @Test(arguments: [nil] + PermanentRedirect.all, Reply.allCases)
        func aModelsRequestIsntStored(redirect: PermanentRedirect?, reply: Reply) async throws {
            let other = try MockEmbeddingServer(behavior: reply.behavior)
            let otherURL = try await other.start()
            defer { other.stop() }
            var behavior = reply.behavior
            if let redirect {
                let location = redirect.toAnotherOrigin ? otherURL.absoluteString : "/moved"
                behavior = .redirectThen(status: redirect.status, location: location, next: behavior)
            }
            let server = try MockEmbeddingServer(behavior: behavior)
            let url = try await server.start()
            defer { server.stop() }
            let cache = try TemporaryCache()

            let model = OpenAIEmbeddingModel(
                baseURL: url,
                apiKey: "secret",
                model: "m",
                dimension: 3,
                transport: cache.makeSession()
            )
            // Most of these answers make the model throw.
            _ = try? await model.embed(["prompt"], for: .document)

            // The transport doesn't follow a redirect to another origin.
            #expect(server.requests.count == (redirect?.toAnotherOrigin == false ? 2 : 1))
            #expect(other.requests.isEmpty)
            #expect(server.requests.first?.headers["authorization"] == "Bearer secret")
            #expect(server.requests.first?.body["input"] as? [String] == ["prompt"])
            let contents = try await cache.contents()
            for secret in ["secret", "prompt", "reply", "\"embedding\""] {
                #expect(contents.range(of: Data(secret.utf8)) == nil, "The cache has \(secret).")
            }
        }

        /// Answers every request to `stored.invalid` with `{"a":"reply"}`, and lets the session store it.
        private final class StoringURLProtocol: URLProtocol {
            override class func canInit(with request: URLRequest) -> Bool { request.url?.host == "stored.invalid" }
            override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

            override func startLoading() {
                let response = HTTPURLResponse(
                    url: request.url!,
                    statusCode: 200,
                    httpVersion: "HTTP/1.1",
                    headerFields: ["Content-Type": "application/json"]
                )!
                client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .allowed)
                client?.urlProtocol(self, didLoad: Data(#"{"a":"reply"}"#.utf8))
                client?.urlProtocolDidFinishLoading(self)
            }

            override func stopLoading() {}
        }

        @Test func aURLProtocolCantStoreAResponse() async throws {
            let cache = try TemporaryCache()
            let session = cache.makeSession(protocolClasses: [StoringURLProtocol.self])

            let body = try await session.send(
                request: HTTPRequest(
                    method: .post,
                    url: URL(string: "https://stored.invalid/")!,
                    headerFields: [.authorization: "secret"]
                ),
                body: Data("prompt".utf8),
                timeout: .seconds(10)
            ) { _, body in try await body.collect() }

            #expect(body == Data(#"{"a":"reply"}"#.utf8))
            let contents = try await cache.contents()
            for secret in ["secret", "prompt", "reply"] {
                #expect(contents.range(of: Data(secret.utf8)) == nil, "The cache has \(secret).")
            }
        }

        /// A URL session adds `no-cache` for this policy only to a request without a `Cache-Control` field.
        @Test(arguments: [(nil, "no-cache, no-store"), ("max-age=60", "max-age=60, no-store")], [true, false])
        func aRequestKeepsTheSessionsCachePolicy(field: (value: String?, sent: String), inSession: Bool) async throws {
            let server = try MockEmbeddingServer(behavior: .vectors(dimension: 3))
            let url = try await server.start()
            defer { server.stop() }
            let configuration = URLSessionConfiguration.ephemeral
            configuration.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
            if inSession { configuration.httpAdditionalHeaders = field.value.map { ["Cache-Control": $0] } }
            var request = HTTPRequest(url: url)
            if !inSession { request.headerFields[.cacheControl] = field.value }

            _ = try await URLSession(configuration: configuration)
                .send(request: request, body: nil, timeout: .seconds(10)) { _, body in try await body.collect() }

            #expect(server.requests.first?.headers["cache-control"] == field.sent)
        }

        /// A gateway can read directives that the caller's session adds to each request.
        @Test(arguments: ["Cache-Control", "cache-control", "CACHE-CONTROL"], [nil, "no-cache"])
        func aRequestKeepsTheSessionsCacheControl(name: String, value: String?) async throws {
            let server = try MockEmbeddingServer(behavior: .vectors(dimension: 3))
            let url = try await server.start()
            defer { server.stop() }
            let configuration = URLSessionConfiguration.ephemeral
            configuration.httpAdditionalHeaders = [name: "max-age=60, x-gateway=1"]
            var request = HTTPRequest(url: url)
            request.headerFields[.cacheControl] = value

            _ = try await URLSession(configuration: configuration)
                .send(request: request, body: nil, timeout: .seconds(10)) { _, body in try await body.collect() }

            // As in any URL session, the request's own value replaces the session's.
            let expected = "\(value ?? "max-age=60, x-gateway=1"), no-store"
            #expect(server.requests.first?.headers["cache-control"] == expected)
        }

        /// A delegate that starts or cancels each task when the session creates it.
        private final class EagerDelegate: NSObject, URLSessionTaskDelegate {
            private let cancels: Bool

            init(cancels: Bool) { self.cancels = cancels }

            func urlSession(_ session: URLSession, didCreateTask task: URLSessionTask) {
                guard cancels else { return task.resume() }
                task.cancel()
                // The message that the task has ended goes out before the transport sets its own delegate.
                Thread.sleep(forTimeInterval: 0.02)
            }
        }

        @Test(arguments: [true, false])
        func aTaskStartedOrCancelledWhenItsCreatedThrows(cancels: Bool) async throws {
            let server = try MockEmbeddingServer(behavior: .vectors(dimension: 3))
            let url = try await server.start()
            defer { server.stop() }
            let delegate = EagerDelegate(cancels: cancels)
            let session = URLSession(configuration: .ephemeral, delegate: delegate, delegateQueue: nil)
            defer { session.invalidateAndCancel() }

            let error = await #expect(throws: (any Error).self) {
                try await session.send(request: HTTPRequest(url: url), body: nil, timeout: .seconds(10)) {
                    _,
                    body in try await body.collect()
                }
            }

            if cancels {
                #expect((error as? URLError)?.code == .cancelled)
            } else {
                #expect((error as? HTTPTransportError)?.kind == .invalidRequest)
            }
        }

        @Test(arguments: [nil, "no-cache", "max-age=60", "No-Store"])
        func aRequestKeepsItsOwnCacheControl(value: String?) async throws {
            let server = try MockEmbeddingServer(behavior: .vectors(dimension: 3))
            let url = try await server.start()
            defer { server.stop() }
            var request = HTTPRequest(url: url)
            request.headerFields[.cacheControl] = value

            _ = try await URLSession(configuration: .ephemeral)
                .send(request: request, body: nil, timeout: .seconds(10)) { _, body in try await body.collect() }

            let sent = try #require(server.requests.first?.headers["cache-control"]).lowercased()
            let directives = sent.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
            #expect(directives.filter { $0 == "no-store" }.count == 1)
            if let value { #expect(directives.contains(value.lowercased())) }
        }
    }
#endif
