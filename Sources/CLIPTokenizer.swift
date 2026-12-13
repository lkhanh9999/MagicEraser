import Foundation

final class CLIPTokenizer {
    static let maxLength = 77
    static let startOfTextToken = 49406
    static let endOfTextToken = 49407

    private let encoder: [String: Int]
    private let bpeRanks: [TokenPair: Int]
    private let byteEncoder: [UInt8: Character]
    private let tokenRegex: NSRegularExpression

    private struct TokenPair: Hashable {
        let first: String
        let second: String
    }

    init() throws {
        guard let vocabURL = Bundle.main.url(forResource: "clipseg_vocab", withExtension: "json"),
              let mergesURL = Bundle.main.url(forResource: "clipseg_merges", withExtension: "txt") else {
            throw NSError(
                domain: "CLIPTokenizer",
                code: -1,
                userInfo: [NSLocalizedDescriptionKey: "Thiếu file clipseg_vocab.json hoặc clipseg_merges.txt trong bundle."]
            )
        }

        let vocabData = try Data(contentsOf: vocabURL)
        let decodedVocab = try JSONDecoder().decode([String: Int].self, from: vocabData)
        self.encoder = decodedVocab

        let mergesText = try String(contentsOf: mergesURL, encoding: .utf8)
        var ranks: [TokenPair: Int] = [:]
        var rankIndex = 0
        for line in mergesText.components(separatedBy: .newlines) {
            if line.isEmpty || line.hasPrefix("#version") { continue }
            let parts = line.split(separator: " ", maxSplits: 1).map(String.init)
            if parts.count == 2 {
                ranks[TokenPair(first: parts[0], second: parts[1])] = rankIndex
                rankIndex += 1
            }
        }
        self.bpeRanks = ranks
        self.byteEncoder = Self.buildByteEncoder()

        let pattern = #"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]+|[^\s\p{L}\p{N}]+"#
        self.tokenRegex = try NSRegularExpression(pattern: pattern, options: [.caseInsensitive])
    }

    func encode(_ text: String) -> (inputIDs: [Int64], attentionMask: [Int64]) {
        let cleaned = text
            .replacingOccurrences(of: "\\s+", with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()

        var bpeTokens: [Int] = [Self.startOfTextToken]

        let nsText = cleaned as NSString
        let matches = tokenRegex.matches(in: cleaned, range: NSRange(location: 0, length: nsText.length))

        for match in matches {
            let word = nsText.substring(with: match.range)
            let mapped = String(word.utf8.compactMap { byteEncoder[$0] })
            guard !mapped.isEmpty else { continue }

            for piece in bpe(mapped) {
                if let tokenID = encoder[piece] {
                    bpeTokens.append(tokenID)
                }
            }
            if bpeTokens.count >= Self.maxLength - 1 {
                break
            }
        }

        if bpeTokens.count > Self.maxLength - 1 {
            bpeTokens = Array(bpeTokens.prefix(Self.maxLength - 1))
        }
        bpeTokens.append(Self.endOfTextToken)

        let validCount = bpeTokens.count
        var inputIDs = [Int64](repeating: Int64(Self.endOfTextToken), count: Self.maxLength)
        var attentionMask = [Int64](repeating: 0, count: Self.maxLength)

        for i in 0..<validCount {
            inputIDs[i] = Int64(bpeTokens[i])
            attentionMask[i] = 1
        }

        return (inputIDs, attentionMask)
    }

    private func bpe(_ token: String) -> [String] {
        var word = token.map { String($0) }
        guard !word.isEmpty else { return [] }
        word[word.count - 1] += "</w>"

        if word.count == 1 {
            return word
        }

        while true {
            var bestPair: TokenPair?
            var bestRank = Int.max

            for i in 0..<(word.count - 1) {
                let pair = TokenPair(first: word[i], second: word[i + 1])
                if let rank = bpeRanks[pair], rank < bestRank {
                    bestRank = rank
                    bestPair = pair
                }
            }

            guard let bigram = bestPair else { break }

            var newWord: [String] = []
            var i = 0
            while i < word.count {
                if i < word.count - 1, word[i] == bigram.first, word[i + 1] == bigram.second {
                    newWord.append(bigram.first + bigram.second)
                    i += 2
                } else {
                    newWord.append(word[i])
                    i += 1
                }
            }
            word = newWord
            if word.count == 1 { break }
        }

        return word
    }

    private static func buildByteEncoder() -> [UInt8: Character] {
        var bs: [Int] = Array(33...126) + Array(161...172) + Array(174...255)
        var cs = bs
        var n = 0
        for b in 0..<256 {
            if !bs.contains(b) {
                bs.append(b)
                cs.append(256 + n)
                n += 1
            }
        }
        var dict: [UInt8: Character] = [:]
        for (b, c) in zip(bs, cs) {
            if let scalar = UnicodeScalar(c) {
                dict[UInt8(b)] = Character(scalar)
            }
        }
        return dict
    }
}