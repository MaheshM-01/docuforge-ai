"""
DocuForge Enterprise Telecom KYC - Real-World Sample Data Downloader
Downloads real-world public KYC and identity document samples for validation.
"""

import urllib.request
import urllib.error
import ssl
from pathlib import Path

SAMPLE_URLS = {
    "real_online_aadhaar_specimen.jpg": "https://upload.wikimedia.org/wikipedia/commons/3/3f/A_sample_of_Aadhaar_card.jpg",
    "real_online_aadhaar_pvc.jpg": "https://upload.wikimedia.org/wikipedia/commons/7/73/Aadhar_PVC_Front.jpg",
    "real_online_aadhaar_blurred.jpg": "https://upload.wikimedia.org/wikipedia/commons/1/1c/AadharBlurred.jpg"
}

def download_samples(target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    # Configure unverified SSL context for varied environments
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    headers = {
        "User-Agent": "DocuForgeKYCResearchBot/1.0 (contact: admin@docuforge.ai)"
    }

    print("======================================================================")
    print("      DocuForge Enterprise KYC - Real Data Ingestion Subsystem       ")
    print("======================================================================")

    for filename, url in SAMPLE_URLS.items():
        out_path = target_dir / filename
        print(f"Fetching: {filename} from {url[:60]}...")
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=15, context=ctx) as response:
                data = response.read()
                out_path.write_bytes(data)
                print(f"  [SUCCESS] Saved {len(data)} bytes -> {out_path.name}")
        except Exception as e:
            print(f"  [FAILED] Could not download {filename}: {e}")

    print("======================================================================")

if __name__ == "__main__":
    samples_dir = Path(__file__).resolve().parent.parent / "data" / "samples"
    download_samples(samples_dir)
