import Foundation
import HTTPTypes
import Testing

@testable import AnyEmbeddingModel

@Suite("Error descriptions")
struct ErrorDescriptionTests {
    @Test("An app that shows an error's localized description gets the error's own text")
    func localizedDescriptions() {
        let errors: [(any Error, String)] = [
            (EmbeddingError.emptyText(index: 2), "Empty text at index 2"),
            (EmbeddingError.unavailable("No model."), "Unavailable: No model."),
            (EmbeddingError.dimensionMismatch(expected: 3, actual: 5), "Dimension mismatch: expected 3, got 5"),
            (
                HTTPTransportError(kind: .httpError, response: HTTPResponse(status: 404), body: Data("No m.".utf8)),
                "HTTP error (Status 404): No m."
            ),
        ]
        for (error, text) in errors {
            #expect(error.localizedDescription == text)
            #expect(String(describing: error) == text)
        }
    }

    @Test("A localized description doesn't show a key that the error withholds")
    func withheldKey() {
        let key = "sk-secret"
        let error = HTTPTransportError(
            kind: .httpError,
            response: HTTPResponse(status: 401),
            body: Data("Bad key \(key)".utf8)
        )
        #expect(error.localizedDescription.contains(key))
        let screened = OpenAIEmbeddingModel.screened(error, with: CredentialScreen(credential: key))
        #expect(
            screened.localizedDescription == "HTTP error (Status 401): \(OpenAIEmbeddingModel.withheldMessage)"
        )
    }
}
