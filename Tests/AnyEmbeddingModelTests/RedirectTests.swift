#if canImport(Network)
    import Foundation
    import Testing

    @testable import AnyEmbeddingModel

    #if AsyncHTTPClient
        import AsyncHTTPClient
    #endif

    /// A transport that a test sends requests with.
    struct NamedTransport: Sendable, CustomTestStringConvertible {
        let name: String
        let transport: any HTTPTransport

        var testDescription: String { name }

        /// Every transport that the package provides in this build.
        static var all: [NamedTransport] {
            var transports = [
                NamedTransport(name: "URLSession", transport: URLSession(configuration: .ephemeral)),
                NamedTransport(name: "default", transport: makeDefaultTransport()),
            ]
            #if AsyncHTTPClient
                transports.append(NamedTransport(name: "HTTPClient.shared", transport: HTTPClient.shared))
            #endif
            return transports
        }
    }

    @Suite("Redirects", .serialized)
    struct RedirectTests {
        @Test(
            "A redirect to another origin isn't followed",
            arguments: NamedTransport.all,
            [307, 308]
        )
        func crossOriginRedirect(transport: NamedTransport, status: Int) async throws {
            let target = try MockEmbeddingServer(behavior: .vectors(dimension: 3))
            let targetURL = try await target.start()
            defer { target.stop() }

            for apiKey in ["sk-redirect-test", ""] {
                let location = targetURL.appendingPathComponent("embeddings").absoluteString
                let origin = try MockEmbeddingServer(
                    behavior: .text(status: status, body: "", headers: ["Location": location])
                )
                let originURL = try await origin.start()
                defer { origin.stop() }

                let model = OpenAIEmbeddingModel(
                    baseURL: originURL,
                    apiKey: apiKey,
                    model: "m",
                    dimension: 3,
                    transport: transport.transport
                )
                do {
                    _ = try await model.embed(["a"], for: .document)
                    Issue.record("The embedding succeeded through a redirect to another origin.")
                } catch let error as HTTPTransportError {
                    #expect(error.kind == .httpError)
                    #expect(error.response?.status.code == status)
                }
                #expect(origin.requests.count == 1)
                #expect(target.requests.isEmpty, "The other origin received a request.")
            }
        }

        @Test(
            "Two URLs have the same origin if their schemes, hosts, and ports match",
            arguments: [
                ("https://a.example/v1", "https://a.example/v2?q=1#f", true),
                ("https://a.example/", "http://a.example/", false),
                ("https://a.example/", "https://b.example/", false),
                ("https://a.example/", "https://a.example.b.example/", false),
                ("https://a.example/", "https://api.a.example/", false),
                ("https://a.example:8443/", "https://a.example:8444/", false),
                ("https://a.example:8443/", "https://a.example/", false),
                ("https://a.example/", "HTTPS://A.Example/", true),
                ("https://a.example/", "https://a.example:443/", true),
                ("http://a.example/", "http://a.example:80/", true),
                ("https://a.example/", "https://a.example:80/", false),
                // The same port doesn't make up for another scheme.
                ("http://a.example:443/", "https://a.example/", false),
                // A user isn't part of the origin, and it can look like a host.
                ("https://a.example/", "https://user:pass@a.example/", true),
                ("https://a.example/", "https://a.example@b.example/", false),
                // A URL without a host has no origin.
                ("file:///v1", "file:///v1", false),
                ("/v1", "/v1", false),
            ]
        )
        func sameOrigin(first: String, second: String, expected: Bool) throws {
            let first = try #require(URL(string: first))
            let second = try #require(URL(string: second))
            #expect(haveSameOrigin(first, second) == expected)
            #expect(haveSameOrigin(second, first) == expected)
        }

        /// A 303 changes the request to a `GET` without a body, which has no use for the key.
        @Test("A URL session follows a 303 to the same origin without the key")
        func seeOther() async throws {
            let server = try MockEmbeddingServer(
                behavior: .redirect(status: 303, locations: ["/v1/embeddings": "/v2/result"], dimension: 3)
            )
            let url = try await server.start()
            defer { server.stop() }

            let model = OpenAIEmbeddingModel(
                baseURL: url,
                apiKey: "sk-redirect-test",
                model: "m",
                dimension: 3,
                transport: URLSession(configuration: .ephemeral)
            )
            // The answer to a request without texts has no vectors.
            await #expect(throws: EmbeddingError.wrongVectorCount(expected: 1, actual: 0)) {
                try await model.embed(["a"], for: .document)
            }
            #expect(server.requests.map(\.path) == ["/v1/embeddings", "/v2/result"])
            #expect(server.requests.map { $0.headers["authorization"] } == ["Bearer sk-redirect-test", nil])
            #expect(server.requests.last?.body.isEmpty == true)
        }

        /// AsyncHTTPClient returns these redirects instead, because following them sends the body again.
        @Test("A URL session follows a redirect to the same origin with the key and the body", arguments: [307, 308])
        func sameOriginRedirect(status: Int) async throws {
            // The second redirect checks that the key isn't lost after the first one.
            let locations = ["/v1/embeddings": "/v1/embeddings/", "/v1/embeddings/": "/v2/embeddings"]
            let server = try MockEmbeddingServer(
                behavior: .redirect(status: status, locations: locations, dimension: 3)
            )
            let url = try await server.start()
            defer { server.stop() }

            for (apiKey, authorization) in [("sk-redirect-test", "Bearer sk-redirect-test"), ("", nil)] {
                let earlier = server.requests.count
                let model = OpenAIEmbeddingModel(
                    baseURL: url,
                    apiKey: apiKey,
                    model: "m",
                    dimension: 3,
                    transport: URLSession(configuration: .ephemeral)
                )
                let vectors = try await model.embed(["a"], for: .document)
                #expect(vectors.count == 1)
                let requests = server.requests.dropFirst(earlier)
                #expect(requests.map(\.path) == ["/v1/embeddings", "/v1/embeddings/", "/v2/embeddings"])
                #expect(requests.map { $0.headers["authorization"] } == [authorization, authorization, authorization])
                #expect(requests.allSatisfy { $0.body["input"] as? [String] == ["a"] })
            }
        }
    }
#endif
