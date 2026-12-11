//! Encodeur PNG minimal écrit à la main : RGB 8 bits, sans compression (zlib à blocs « stockés »),
//! filtre 0 sur chaque ligne. Fichiers plus lourds qu'un PNG compressé, mais valides et lisibles partout.

/// Plus grand bloc deflate stocké.
const STORED_MAX: usize = 65_535;

/// CRC-32 (polynôme réfléchi 0xEDB88320), table calculée à la demande.
pub fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (n, entry) in table.iter_mut().enumerate() {
        let mut c = n as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
        *entry = c;
    }
    !data.iter().fold(!0u32, |c, &b| {
        table[((c ^ u32::from(b)) & 0xFF) as usize] ^ (c >> 8)
    })
}

pub fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in data {
        a = (a + u32::from(byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    (b << 16) | a
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// Encode une image RGB (`width * height * 3` octets, lignes du haut vers le bas).
pub fn encode(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    let row = width as usize * 3;
    assert_eq!(rgb.len(), row * height as usize, "taille de l'image RGB");
    // Lignes précédées de leur octet de filtre (0 : aucun).
    let mut raw = Vec::with_capacity((row + 1) * height as usize);
    for line in rgb.chunks(row) {
        raw.push(0);
        raw.extend_from_slice(line);
    }
    // zlib : en-tête (deflate, fenêtre 32 Ko, niveau minimal, somme de contrôle valide), blocs stockés, Adler-32.
    let mut zlib = vec![0x78, 0x01];
    let blocks = raw.chunks(STORED_MAX).count().max(1);
    for (i, block) in raw.chunks(STORED_MAX).enumerate() {
        zlib.push(u8::from(i + 1 == blocks));
        let len = block.len() as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(block);
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8 bits, RGB, deflate, filtre adaptatif, sans entrelacement
    chunk(&mut png, b"IHDR", &ihdr);
    chunk(&mut png, b"IDAT", &zlib);
    chunk(&mut png, b"IEND", &[]);
    png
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
