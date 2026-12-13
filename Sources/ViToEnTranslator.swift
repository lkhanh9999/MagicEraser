import Foundation

enum ViToEnTranslator {
    private static func normalize(_ input: String) -> String {
        let lower = input.lowercased()
            .replacingOccurrences(of: "đ", with: "d")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let folded = lower.folding(
            options: .diacriticInsensitive,
            locale: Locale(identifier: "en_US_POSIX")
        )
        let cleaned = folded.unicodeScalars.map { scalar -> Character in
            CharacterSet.alphanumerics.contains(scalar) ? Character(scalar) : " "
        }
        let tokens = String(cleaned)
            .components(separatedBy: .whitespacesAndNewlines)
            .filter { !$0.isEmpty }
        return tokens.joined(separator: " ")
    }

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

            // Đồ ăn & thức uống
            ("ly ca phe", "coffee cup"),
            ("coc ca phe", "coffee cup"),
            ("tach ca phe", "coffee cup"),
            ("ca phe", "coffee"),
            ("ly tra sua", "bubble tea cup"),
            ("tra sua", "bubble tea"),
            ("banh kem", "birthday cake"),
            ("banh ngot", "cake"),
            ("banh mi", "bread"),
            ("qua tao", "apple"),
            ("qua cam", "orange fruit"),
            ("trai cay", "fruit"),
            ("bat pho", "bowl of noodle soup"),
            ("dia com", "plate of food"),
            ("ly ruou vang", "wine glass"),
            ("chai ruou", "wine bottle"),
            ("chai nuoc", "water bottle"),
            ("ly nuoc", "glass of water"),

            // Đồ vật, nội thất, phụ kiện
            ("thung rac", "trash can"),
            ("tui ni long", "plastic bag"),
            ("tui xach", "handbag"),
            ("ba lo", "backpack"),
            ("va li", "suitcase"),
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
            ("vuong mien", "crown"),
            ("vong hoa", "flower crown"),
            ("cai mu", "hat"),
            ("cai non", "hat"),
            ("non la", "conical hat"),
            ("cai o", "umbrella"),
            ("cay du", "umbrella"),
            ("doi giay", "shoes"),
            ("quan ao", "clothes"),
            ("ao khoac", "jacket"),
            ("ao dai", "vietnamese ao dai dress"),
            ("cai ban", "table"),
            ("cai ghe", "chair"),
            ("ghe sofa", "sofa"),
            ("cai giuong", "bed"),
            ("cai goi", "pillow"),
            ("den long", "lantern"),
            ("den ngu", "table lamp"),
            ("ngon nen", "candle"),
            ("quyen sach", "book"),
            ("cuon sach", "book"),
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
            ("chu meo", "cat"),
            ("meo muop", "tabby cat"),
            ("meo con", "kitten"),
            ("con cho", "dog"),
            ("chu cho", "dog"),
            ("cho con", "puppy"),
            ("cho corgi", "corgi dog"),
            ("con tho", "rabbit"),
            ("con chim", "bird"),
            ("con ca", "fish"),
            ("ca chep", "koi fish"),
            ("con ngua", "horse"),
            ("con bo", "cow"),
            ("con buom", "butterfly"),
            ("binh hoa", "vase of flowers"),
            ("lo hoa", "vase of flowers"),
            ("chau hoa", "potted flowers"),
            ("chau cay", "potted plant"),
            ("cay thong noel", "christmas tree"),
            ("cay thong", "pine tree"),
            ("hoa anh dao", "cherry blossoms"),
            ("hoa huong duong", "sunflower"),
            ("hoa sen", "lotus flower"),
            ("hoa hong", "rose"),
            ("bong hoa", "flower"),
            ("bo hoa", "bouquet of flowers"),
            ("cay xanh", "green tree"),
            ("cai cay", "tree"),
            ("canh cay", "tree branch"),
            ("la cay", "leaves"),
            ("bai co", "grass"),
            ("dam may", "cloud"),
            ("bau troi", "sky"),
            ("cau vong", "rainbow"),
            ("phao hoa", "fireworks"),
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
            ("tuyet roi", "falling snow"),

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
            ("dang yeu", "cute"),
            ("co dien", "vintage"),
            ("hien dai", "modern"),
            ("chan thuc", "realistic"),
            ("ngoai troi", "outdoor"),
            ("ban dem", "night"),
            ("hoang hon", "sunset"),
            ("dang ngoi", "sitting"),
            ("dang ngu", "sleeping"),
            ("dang bay", "flying")
        ]
        return raw
            .map { (normalize($0.0), $0.1) }
            .sorted { $0.vi.count > $1.vi.count }
    }()

    private static let fillerWords: Set<String> = [
        "xoa", "bo", "hay", "giup", "toi", "lam", "on", "them", "vao", "dat",
        "mot", "nhung", "cac", "cai", "chiec", "con", "chu", "be", "buc", "tam",
        "o", "tai", "tren", "duoi", "ben", "canh", "trong", "ngoai", "giua",
        "phai", "trai", "phia", "dang", "dung", "ngoi", "nam", "chay", "di",
        "va", "voi", "cua", "mau", "cho", "len", "xuong"
    ]

    static func translateForDetection(_ input: String) -> [String] {
        let separators = CharacterSet(charactersIn: ",;\n")
        let rawParts = input
            .components(separatedBy: separators)
            .flatMap { $0.components(separatedBy: " và ") }
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }

        let parts = rawParts.isEmpty
            ? [input.trimmingCharacters(in: .whitespacesAndNewlines)]
            : rawParts
        return parts.compactMap { part in
            let translated = translatePhrase(part)
            return translated.isEmpty ? nil : translated
        }
    }

    static func translateForGeneration(_ input: String) -> String {
        let base = translatePhrase(input)
        guard !base.isEmpty else { return "" }
        return "\(base), photorealistic, natural lighting, sharp focus, realistic shadows, high quality"
    }

    private static func translatePhrase(_ raw: String) -> String {
        var text = " " + normalize(raw) + " "
        var extracted: [String] = []

        for entry in phraseEntries {
            let pattern = " \(entry.vi) "
            if text.contains(pattern) {
                extracted.append(entry.en)
                text = text.replacingOccurrences(of: pattern, with: " ")
            }
        }

        let leftover = text
            .components(separatedBy: .whitespacesAndNewlines)
            .filter { !$0.isEmpty && !fillerWords.contains($0) }

        if extracted.isEmpty {
            return leftover.joined(separator: " ")
        }

        let colorSet: Set<String> = [
            "white", "black", "red", "blue", "green", "yellow", "pink",
            "orange", "purple", "brown", "gray", "small", "large", "big",
            "cute", "beautiful", "vintage", "modern"
        ]
        let modifiers = extracted.filter { colorSet.contains($0) }
        let nouns = extracted.filter { !colorSet.contains($0) }
        let ordered = modifiers + nouns + leftover
        return ordered.joined(separator: " ")
    }
}
