# colab-serve

[![CI](https://github.com/BurakErguvn/colab-serve/actions/workflows/ci.yml/badge.svg)](https://github.com/BurakErguvn/colab-serve/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

> **[Read in English (README.md)](README.md)**

**Google Colab GPU'ları üzerinde sıfıra ölçeklenen (scale-to-zero) OpenAI-uyumlu LLM sunucusu** — otomatik `L4 / A100 / G4` GPU seçimi, VPS/FRP/Caddy gerektirmeyen yerel OpenSSH tüneli ve **OpenCode**, **Pi** ile çoklu-agent orkestratörleri için yerleşik düşünme gücü (`reasoning_effort`) desteği.

`llama.cpp` üzerinden **herhangi bir Hugging Face GGUF modeliyle** çalışır; varsayılan hazır profil olarak **`Qwen4-35B-A3B`** ile gelir.

---

## Mimari

```mermaid
flowchart LR
    H["OpenCode / Pi / Agent'lar"] -->|"OpenAI API\n(model + reasoning_effort)"| P["colab-serve\nYerel Proxy (127.0.0.1:8000)"]
    P --> S["İç Otomatik Ölçekleyici\n(Burst Toplama · GPU Seçimi · Terfi · 10 dk Idle Kapanma)"]
    S -->|"colab new / exec / stop\nssh --proxy-mode tüneli"| VM["Google Colab GPU VM\n(L4 · A100 · G4)"]
    HF["Hugging Face Hub\n(hf_transfer ile GGUF)"] -->|"~1-2 dk taze indirme\nyerel NVMe SSD'ye"| VM
    VM -->|"127.0.0.1:8080\nllama-server"| P
```

OpenCode, Pi veya orkestratörünüz arka planda `L4`, `A100` ya da `G4` çalıştığını hiç bilmez. Karşısında standart bir OpenAI endpoint'i (`http://127.0.0.1:8000/v1`), **düşünme gücü (`reasoning_effort`)** ve **context window** görür; GPU seçimi, tünel, terfi ve kapanma tamamen `colab-serve` içinde otomatik yürütülür.

---

## Öne Çıkan Özellikler

- **Sıfıra Ölçeklenme (10 Dakika Idle Kapanma):** İlk istekte Colab GPU VM'i otomatik açar, aktif istek kalmadıktan **10 dakika** (`600s`, ayarlanabilir) sonra `colab stop` ile kapatır. Her oturumun başında/sonunda `colab usage` farkını loglar.
- **İç Otomatik GPU Ölçekleyici:**
  - **Soğuk başlangıçta burst toplama (`2.5 sn`):** Orkestratör aynı anda 8 agent gönderdiğinde ilk 2.5 saniyede istekleri toplayıp `L4`'e hiç uğramadan doğrudan `G4`/`A100` açar.
  - **Otomatik katman seçimi:**
    | Eşzamanlı Agent | Context İhtiyacı | Hedef Colab GPU | Varsayılan Qwen4 Quant | Slot / Toplam Context |
    | :---: | :---: | :---: | :---: | :---: |
    | `1 – 2` | `<= 64K` | **L4 (24 GB)** | `UD-IQ4_XS` | `2 slot / 128K` (Engram Host RAM'de) |
    | `3 – 5` | `64K – 128K` | **A100 (40/80 GB)** | `UD-Q4_K_M` | `6 slot / 384K` (40GB/80GB otomatik uyum) |
    | `6+` | `> 128K` | **G4 (96 GB RTX PRO 6000)** | `UD-Q4_K_M` | `8 slot / 512K` (Engram VRAM'de) |
  - **Otomatik kota fallback'i:** `G4 → A100 → L4` (kota doluysa bekleme süresiyle alt karta düşer).
  - **Sıcak oturumda otomatik terfi (Drain & Promote):** `L4` açıkken ani çoklu agent yükü veya büyük prompt gelirse yeni istekleri kuyrukta tutar, mevcut isteği tamamlayıp `A100`/`G4`'e geçer.
- **VPS / FRP / Caddy Yok:** Resmi `google-colab-cli`'nin `colab ssh --proxy-mode` özelliğini OpenSSH `ProxyCommand` olarak kullanır ve uzak `127.0.0.1:8080` portunu doğrudan yerel `127.0.0.1:18080` portuna tüneller.
- **Hızlı Soğuk Başlatma:** `ggml-org/llama.cpp` GitHub Release'lerinden hazır Ubuntu CUDA binary'sini ve Hugging Face Hub'dan `hf_transfer` ile GGUF dosyalarını doğrudan Colab yerel NVMe SSD'sine indirir (~1.5–3 dk; yavaş Google Drive FUSE darboğazı yok).
- **Yerleşik Düşünme Gücü Ayarı (`Qwen4-35B-A3B`):** `reasoning_effort` (`off`/`none`, `low`, `high`, `xhigh`), `preserve_thinking`, opsiyonel model alias'ları (`qwen4-35b-a3b:low`, `:high`, `:xhigh`, `:off`) ve istemci elle ezmediyse Qwen4'ün resmi sampling parametrelerini otomatik uygular.
- **Herhangi Bir GGUF Modeli:** CLI bayrakları veya `.env` ile Llama, DeepSeek, Gemma, Mistral ya da Qwen3/4 GGUF modellerini tek komutla çalıştırabilirsiniz.

---

## Gereksinimler

- **Linux veya macOS**, `ssh` istemcisi ve bir SSH anahtarı (ör. `~/.ssh/id_ed25519`, yoksa `ssh-keygen -t ed25519` ile oluşturabilirsiniz).
- **Python 3.11+** ve [`uv`](https://docs.astral.sh/uv/).
- Resmi **[`google-colab-cli`](https://github.com/googlecolab/google-colab-cli)** (`uv tool install google-colab-cli`) ve GPU kredisi bulunan bir Google Colab hesabı (Colab Pro / Google AI Pro / Ultra).

---

## Hızlı Başlangıç

### 1. Kurulum

```bash
git clone https://github.com/BurakErguvn/colab-serve.git
cd colab-serve
uv sync
```

### 2. Tek Seferlik Colab CLI Girişi

Terminalde bir kez Google OAuth girişini tamamlayın (token sistem keyring'inde saklanır):

```bash
colab whoami
```

### 3. Ortam Kontrolü

```bash
uv run colab-serve check
```

### 4. Yerel OpenAI Proxy'yi Başlatma

**Varsayılan hazır profil (`Qwen4-35B-A3B`):**

```bash
uv run colab-serve serve
```

**Başka bir Hugging Face GGUF modeli çalıştırmak için:**

```bash
uv run colab-serve serve \
  --hf-repo bartowski/Llama-3.3-70B-Instruct-GGUF \
  --model-id llama-3.3-70b \
  --quant Q4_K_M \
  --no-reasoning \
  --no-engram-offload
```

OpenAI-uyumlu API artık `http://127.0.0.1:8000/v1` adresinde hazırdır.

---

## Harness Entegrasyonu

- **OpenCode:** [`examples/opencode.json`](examples/opencode.json) dosyasını OpenCode yapılandırmanıza ekleyin.
- **Pi:** [`examples/pi-models.json`](examples/pi-models.json) dosyasını Pi model yapılandırmanıza ekleyin.
- **Doğrudan `curl` testi:**

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "reasoning_effort": "low",
    "messages": [{"role": "user", "content": "Python ile quicksort yaz."}]
  }'
```

---

## İzleme ve Yönetim

```bash
# Aktif GPU, VRAM, idle geri sayımı ve kredi tüketim geçmişini göster
uv run colab-serve status

# Aktif Colab GPU oturumunu anında kapat
uv run colab-serve stop

# Tüm Colab oturumlarını zorla temizle
uv run colab-serve stop --force-colab
```

### Yönetim HTTP Uçları

| Uç | Metod | Açıklama |
| :--- | :---: | :--- |
| `/health` | `GET` | Hafif proxy ve oturum durumu |
| `/admin/status` | `GET` | Aktif GPU, VRAM, slotlar, soğuk başlatma süreleri ve CU geçmişi |
| `/admin/prewarm` | `POST` | Opsiyonel ön-ısıtma (`{"agents": 8, "context": 65536}`) |
| `/admin/shutdown` | `POST` | Aktif Colab VM'ini anında kapat |

---

## Yapılandırma

`.env.example` dosyasını `.env` olarak kopyalayıp düzenleyebilir veya `COLAB_SERVE_*` ortam değişkenlerini kullanabilirsiniz.

---

## Geliştirme ve Testler

Tüm testler sahte/mock backend'lerle yerelde çalışır (sıfır Colab kredisi harcar):

```bash
uv sync --extra dev
uv run pytest -v
```

---

## Notlar

- Google Colab saatlik compute-unit oranları dinamiktir ve haber verilmeksizin değişebilir; `colab-serve` her oturumun başında ve sonunda `colab usage` farkını kaydeder.
- Aracı [Google Colab Hizmet Şartları](https://research.google.com/colaboratory/tos_v6.html) çerçevesinde kullanın. Colab, 7/24 üretim API barındırmaktan ziyade etkileşimli geliştirme, deneme ve anlık çoklu-agent iş yükleri için uygundur.

## Lisans

[Apache License 2.0](LICENSE) ile lisanslanmıştır.
