import Foundation

enum ViToEnTranslator {
    // Chuẩn hóa tiếng Việt (xử lý cả có dấu và không dấu)
    private static func normalize(_ input: String) -> String {
        let lower = input.lowercased()
            .replacingOccurrences(of: "đ", with: "d")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let folded = lower.folding(options: .diacriticInsensitive, locale: Locale(identifier: "en_US_POSIX"))
        let tokens = folded.components(separatedBy: .whitespacesAndNewlines).filter { !$0.isEmpty }
        return tokens.joined(separator: " ")
    }

    // Cụm từ dài ưu tiên khớp trước
    private static let phraseEntries: [(vi: String, en: String)] = {
        let raw: [(String, String)] = [
            // Người & bộ phận
            ("nguoi di bo", "pedestrian"),
            ("nguoi qua duong", "person walking"),
            ("nguoi dan ong", "man"),
            ("nguoi phu nu", "woman"),
            ("dan ong", "man"),
            ("phu nu", "woman"),
            ("em be", "baby"),
            ("tre em", "child"),
            ("co gai", "girl"),
            ("chang trai", "boy"),
            ("dam dong", "crowd of people"),
            ("khuon mat", "face"),
            ("ban tay", "hand"),
            ("canh tay", "arm"),
            ("mai toc", "hair"),
            ("nguoi", "person"),

            // Xe cộ & giao thông
            ("xe may", "motorcycle"),
            ("xe mo to", "motorcycle"),
            ("xe dap", "bicycle"),
            ("xe hoi", "car"),
            ("o to", "car"),
            ("xe o to", "car"),
            ("xe tai", "truck"),
            ("xe buyt", "bus"),
            ("xe khach", "bus"),
            ("bien so xe", "license plate"),
            ("bien so", "license plate"),
            ("den giao thong", "traffic light"),
            ("cot den", "street light"),
            ("cot dien", "utility pole"),
            ("tru dien", "utility pole"),
            ("day dien", "power lines"),
            ("bien bao", "traffic sign"),
            ("vach ke duong", "road markings"),
            ("may bay", "airplane"),
            ("tau hoa", "train"),
            ("thuyen", "boat"),
            ("tau thuyen", "boat"),

            // Đồ vật, rác, ngoại cảnh
            ("thung rac", "trash can"),
            ("tui ni long", "plastic bag"),
            ("tui xach", "handbag"),
            ("ba lo", "backpack"),
            ("va li", "suitcase"),
            ("chai nuoc", "water bottle"),
            ("ly ca phe", "coffee cup"),
            ("coc ca phe", "coffee cup"),
            ("tach ca phe", "coffee cup"),
            ("cai coc", "cup"),
            ("cai chen", "bowl"),
            ("cai bat", "bowl"),
            ("cai dia", "plate"),
            ("dien thoai", "smartphone"),
            ("may tinh xach tay", "laptop"),
            ("may anh", "camera"),
            ("kinh ram", "sunglasses"),
            ("mat kinh", "eyeglasses"),
            ("dong ho", "watch"),
            ("mu bao hiem", "helmet"),
            ("non bao hiem", "helmet"),
            ("cai mu", "hat"),
            ("cai non", "hat"),
            ("cai o", "umbrella"),
            ("cay du", "umbrella"),
            ("doi giay", "shoes"),
            ("quan ao", "clothes"),
            ("ao khoac", "jacket"),
            ("cai ban", "table"),
            ("cai ghe", "chair"),
            ("ghe sofa", "sofa"),
            ("cai giuong", "bed"),
            ("cai goi", "pillow"),
            ("cua so", "window"),
            ("cua ra vao", "door"),
            ("hang rao", "fence"),
            ("buc tuong", "wall"),
            ("mai nha", "roof"),
            ("ngoi nha", "house"),
            ("toa nha", "building"),
            ("cay cau", "bridge"),

            // Thiên nhiên & động vật
            ("con meo", "cat"),
            ("con cho", "dog"),
            ("con chim", "bird"),
            ("con ca", "fish"),
            ("con ngua", "horse"),
            ("con bo", "cow"),
            ("con buom", "butterfly"),
            ("bong hoa", "flower"),
            ("hoa hong", "rose"),
            ("bo hoa", "bouquet of flowers"),
            ("cay xanh", "green tree"),
            ("cai cay", "tree"),
            ("canh cay", "tree branch"),
            ("la cay", "leaves"),
            ("bai co", "grass"),
            ("dam may", "cloud"),
            ("bau troi", "sky"),
            ("mat troi", "sun"),
            ("mat trang", "moon"),
            ("ngon nui", "mountain"),
            ("bien", "ocean"),
            ("song", "river"),
            ("hon da", "rock"),

            // Chữ, logo, ánh sáng, bóng
            ("chu viet", "text"),
            ("van ban", "text"),
            ("hinh mo", "watermark"),
            ("logo", "logo"),
            ("bang hieu", "signboard"),
            ("cai bong", "shadow"),
            ("bong ram", "shadow"),
            ("bong do", "shadow"),
            ("anh sang", "light"),
            ("ngon lua", "fire"),
            ("khoi", "smoke"),

            // Màu sắc & tính từ
            ("mau trang", "white"),
            ("mau den", "black"),
            ("mau do", "red"),
            ("mau xanh duong", "blue"),
            ("mau xanh nuoc bien", "blue"),
            ("mau xanh la", "green"),
            ("mau vang", "yellow"),
            ("mau hong", "pink"),
            ("mau cam", "orange"),
            ("mau tim", "purple"),
            ("mau nau", "brown"),
            ("mau xam", "gray"),
            ("trang", "white"),
            ("den", "black"),
            ("do", "red"),
            ("xanh duong", "blue"),
            ("xanh la", "green"),
            ("vang", "yellow"),
            ("hong", "pink"),
            ("tim", "purple"),
            ("nau", "brown"),
            ("xam", "gray"),
            ("nho", "small"),
            ("lon", "large"),
            ("to", "big"),
            ("dep", "beautiful"),
            ("de thuong", "cute"),
            ("co dien", "vintage"),
            ("hien dai", "modern"),
            ("chan thuc", "realistic"),
            ("ngoai troi", "outdoor"),
            ("ban dem", "night"),
            ("hoang hon", "sunset")
        ]
        return raw
            .map { (normalize($0.0), $0.1) }
            .sorted { $0.vi.count > $1.vi.count }
    }()

    private static let fillerWords: Set<String> = [
        "xoa", "bo", "hay", "giup", "toi", "lam", "on", "them", "vao", "dat",
        "mot", "nhung", "cac", "cai", "chiec", "con", "buc", "tam", "o", "tai",
        "tren", "duoi", "ben", "canh", "trong", "ngoai", "giua", "phai", "trai",
        "phia", "dang", "dung", "ngoi", "nam", "chay", "di", "va", "voi", "cua"
    ]

    /// Dùng cho CLIPSeg (tìm & xoá nhiều vật thể cách nhau bằng dấu phẩy)
    static func translateForDetection(_ input: String) -> [String] {
        let separators = CharacterSet(charactersIn: ",;\n")
        let rawParts = input
            .components(separatedBy: separators)
            .flatMap { $0.components(separatedBy: " và ") }
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }

        let parts = rawParts.isEmpty ? [input.trimmingCharacters(in: .whitespacesAndNewlines)] : rawParts
        return parts.compactMap { part in
            let translated = translatePhrase(part)
            return translated.isEmpty ? nil : translated
        }
    }

    /// Dùng cho Core ML Stable Diffusion (thêm vật thể)
    static func translateForGeneration(_ input: String) -> String {
        let base = translatePhrase(input)
        guard !base.isEmpty else { return "" }
        return "\(base), realistic photo, natural lighting, detailed, high quality"
    }

    private static func translatePhrase(_ raw: String) -> String {
        var text = " " + normalize(raw) + " "
        var extracted: [String] = []

        // Thay thế các cụm từ trong từ điển theo thứ tự dài -> ngắn
        for entry in phraseEntries {
            let pattern = " \(entry.vi) "
            if text.contains(pattern) {
                extracted.append(entry.en)
                text = text.replacingOccurrences(of: pattern, with: " ")
            }
        }

        // Giữ lại các từ tiếng Anh hoặc danh từ chưa nằm trong từ điển (bỏ từ đệm tiếng Việt)
        let leftover = text
            .components(separatedBy: .whitespacesAndNewlines)
            .filter { !$0.isEmpty && !fillerWords.contains($0) }

        if extracted.isEmpty {
            return leftover.joined(separator: " ")
        }

        // Đưa tính từ màu sắc lên trước danh từ
        let colorSet: Set<String> = ["white", "black", "red", "blue", "green", "yellow", "pink", "orange", "purple", "brown", "gray", "small", "large", "big", "cute"]
        let modifiers = extracted.filter { colorSet.contains($0) }
        let nouns = extracted.filter { !colorSet.contains($0) }
        let ordered = modifiers + nouns + leftover
        return ordered.joined(separator: " ")
    }
}