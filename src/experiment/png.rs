//! Encodeur PNG minimal écrit à la main : RGB 8 bits, sans compression (zlib à blocs « stockés »),
//! filtre 0 sur chaque ligne. Fichiers plus lourds qu'un PNG compressé, mais valides et lisibles partout.

pub fn crc32(_data: &[u8]) -> u32 {
    0
}

pub fn adler32(_data: &[u8]) -> u32 {
    0
}

/// Encode une image RGB (`width * height * 3` octets, lignes du haut vers le bas).
pub fn encode(_width: u32, _height: u32, _rgb: &[u8]) -> Vec<u8> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

    fn be32(b: &[u8]) -> u32 {
        u32::from_be_bytes([b[0], b[1], b[2], b[3]])
    }

    /// Relit notre sortie : chunks et CRC, IHDR, puis IDAT décompressé (blocs stockés) et lignes filtrées.
    fn decode(png: &[u8]) -> (u32, u32, Vec<u8>) {
        assert_eq!(png[..8], SIGNATURE);
        let (mut pos, mut zlib, mut size) = (8, Vec::new(), (0, 0));
        let mut names = Vec::new();
        while pos < png.len() {
            let len = be32(&png[pos..]) as usize;
            let kind = &png[pos + 4..pos + 8];
            let data = &png[pos + 8..pos + 8 + len];
            let crc = be32(&png[pos + 8 + len..]);
            assert_eq!(crc, crc32(&png[pos + 4..pos + 8 + len]), "CRC du chunk");
            names.push(String::from_utf8(kind.to_vec()).unwrap());
            match kind {
                b"IHDR" => {
                    size = (be32(data), be32(&data[4..]));
                    assert_eq!(&data[8..13], &[8, 2, 0, 0, 0]); // 8 bits, RGB, deflate, filtre, sans entrelacement
                }
                b"IDAT" => zlib.extend_from_slice(data),
                _ => {}
            }
            pos += 12 + len;
        }
        assert_eq!(names.first().map(String::as_str), Some("IHDR"));
        assert_eq!(names.last().map(String::as_str), Some("IEND"));
        // zlib : en-tête 2 octets, blocs stockés, Adler-32 final.
        let (mut p, mut raw) = (2, Vec::new());
        loop {
            let last = zlib[p] & 1 == 1;
            assert_eq!(zlib[p] & 0b110, 0, "bloc stocké attendu");
            let len = u16::from_le_bytes([zlib[p + 1], zlib[p + 2]]) as usize;
            let nlen = u16::from_le_bytes([zlib[p + 3], zlib[p + 4]]);
            assert_eq!(nlen, !(len as u16));
            raw.extend_from_slice(&zlib[p + 5..p + 5 + len]);
            p += 5 + len;
            if last {
                break;
            }
        }
        assert_eq!(be32(&zlib[p..]), adler32(&raw));
        let row = size.0 as usize * 3 + 1;
        let mut pixels = Vec::new();
        for line in raw.chunks(row) {
            assert_eq!(line[0], 0, "filtre 0");
            pixels.extend_from_slice(&line[1..]);
        }
        (size.0, size.1, pixels)
    }

    #[test]
    fn crc32_et_adler32_valeurs_de_reference() {
        assert_eq!(crc32(b"IEND"), 0xAE42_6082);
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
        assert_eq!(adler32(b""), 1);
    }

    #[test]
    fn petite_image_aller_retour() {
        let rgb: Vec<u8> = (0..3 * 5 * 3).map(|i| (i * 7) as u8).collect();
        let png = encode(5, 3, &rgb);
        assert_eq!(decode(&png), (5, 3, rgb));
    }

    #[test]
    fn grande_image_sur_plusieurs_blocs() {
        let (w, h) = (300, 200); // 180 200 octets bruts : trois blocs stockés au moins
        let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i % 251) as u8).collect();
        let png = encode(w as u32, h as u32, &rgb);
        assert_eq!(decode(&png), (w as u32, h as u32, rgb));
    }
}
