# colab-serve

[![CI](https://github.com/BurakErguvn/colab-serve/actions/workflows/ci.yml/badge.svg)](https://github.com/BurakErguvn/colab-serve/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.15+](https://img.shields.io/badge/python-3.15+-blue.svg)](https://www.python.org/downloads/)

> **[Read in English (README.md)](README.md)**

**Google Colab GPU'ları üzerinde sıfıra ölçeklenen (scale-to-zero) OpenAI-uyumlu LLM sunucusu** — otomatik `T4 / L4 / A100 / G4` GPU seçimi, VPS/FRP/Caddy gerektirmeyen yerel OpenSSH tüneli ve **OpenCode**, **Pi** ile çoklu-agent orkestratörleri için yerleşik düşünme gücü (`reasoning_effort`) desteği.

`llama.cpp` üzerinden **herhangi bir Hugging Face GGUF modeliyle** çalışır; varsayılan hazır profil olarak **`Qwen4-35B-A3B`** ile gelir.

---

## Mimari

```mermaid
flowchart LR
    H["OpenCode / Pi / Agent'lar"] -->|"OpenAI API\n(model + reasoning_effort)"| P["colab-serve\nYerel Proxy (127.0.0.1:8000)"]
    P --> S["İç Otomatik Ölçekleyici\n(Burst Toplama · GPU Seçimi · Fallback · 10 dk Idle Kapanma)"]
    S -->|"Colab API: açma / silme\ncolab ssh: kurulum ve tünel"| VM["Google Colab GPU VM\n(T4 · L4 · A100 · G4)"]
    HF["Hugging Face Hub\n(huggingface_hub ile GGUF)"] -->|"~1-2 dk taze indirme\nyerel NVMe SSD'ye"| VM
    VM -->|"127.0.0.1:18080\nllama-server"| P
```

OpenCode, Pi veya orkestratörünüz arka planda `T4`, `L4`, `A100` ya da `G4` çalıştığını hiç bilmez. Karşısında standart bir OpenAI endpoint'i (`http://127.0.0.1:8000/v1`), **düşünme gücü (`reasoning_effort`)** ve **context window** görür; GPU seçimi, tünel ve kapanma tamamen `colab-serve` içinde otomatik yürütülür.

Daha ayrıntılı diyagramlar (İngilizce): [docs/model](docs/model/README.md).

---

## Öne Çıkan Özellikler

- **Sıfıra Ölçeklenme (10 Dakika Idle Kapanma):** İlk istekte Colab GPU VM'i otomatik açar, aktif istek kalmadıktan **10 dakika** (`600s`, ayarlanabilir) sonra siler. Her oturumun başında/sonunda `colab usage` farkını loglar.
- **İç Otomatik GPU Ölçekleyici:**
  - **Önce L4:** L4'te çalışabilen her model, kaç istek gelirse gelsin orada başlar. Denemelerimizde Colab'ın gerçekten verdiği GPU L4 oldu; A100 ya da G4 hiç boş çıkmadı. L4 yoksa modeli çalıştırabilen öbür GPU'lar denenir. Varsayılan model için (`colab-serve plan` her model için gösterir):
    | Sıra | Colab GPU | Quant | Slot / İstek Başına Context |
    | :---: | :---: | :---: | :---: |
    | 1 | **L4 (24 GB)** | `UD-IQ4_XS` | `2 slot / 64K` |
    | 2 | **A100 (40/80 GB)** | `UD-Q4_K_M` | `6 slot / 64K` |
    | 3 | **G4 (96 GB RTX PRO 6000)** | `UD-Q4_K_M` | `8 slot / 64K` |
  - **Slotlardan çok istek gelirse fazlası sırada bekler.** Çalışan GPU onları geliş sırasıyla yanıtlar; akışlı istemciler beklerken keepalive yorumu alır. Aynı anda daha çok agent için `nemotron-cascade-3-30b` L4'te 4 slot sunar.
  - **Çalışan GPU, daha büyüğünü aramak için kapatılmaz.** Denemelerimizde Colab ikinci bir GPU vermedi; büyüğünün alınıp alınamayacağı bilinmeden çalışanı kapatmak gerekirdi. Daha büyük GPU'ya geçmek için `colab-serve stop` çalıştırın, sonra [`/admin/prewarm`](#yönetim-http-uçları) ile isteyin.
  - **Context sınırı:** Her preset'te bir istek, prompt ve yanıt birlikte 64K token kullanabilir. Daha uzun prompt `exceed_context_size_error` türünde bir `400` hatası alır, GPU çalışmaya devam eder.
  - **Soğuk başlangıçta burst toplama (`2.5 sn`):** Birlikte gelen istekler tek açılışı paylaşır; GPU'nun ne kadar context sunması gerektiğini aralarındaki en uzun prompt belirler.
  - **Otomatik fallback:** Colab bir GPU'yu vermezse önce daha ucuz uygun kartlar (en yakın düzeyden başlayarak), sonra daha pahalı olanlar denenir. Bekleyen en uzun prompt'a context'i yetmeyen kartlar en sona kalır. Verilmeyen kart bir süre atlanır.
- **VPS / FRP / Caddy Yok:** Resmi `google-colab-cli`'nin `colab ssh --proxy-mode` özelliğini OpenSSH `ProxyCommand` olarak kullanır ve uzak `127.0.0.1:18080` portunu doğrudan yerel `127.0.0.1:18080` portuna tüneller.
- **Hızlı Soğuk Başlatma:** `ggml-org/llama.cpp` GitHub Release'lerinden hazır Ubuntu CUDA binary'sini ve Hugging Face Hub'dan `huggingface_hub` ile GGUF dosyalarını doğrudan Colab yerel NVMe SSD'sine indirir (L4'te ölçülen toplam açılış yaklaşık 2–4,5 dk; yavaş Google Drive FUSE darboğazı yok). Her yeni GPU'ya en yeni llama.cpp sürümü kurulur. Bir sürüm sorun çıkarırsa `COLAB_SERVE_LLAMA_CPP_VERSION` ile eskisini seçebilirsiniz.
- **Yerleşik Düşünme Gücü Ayarı (`Qwen4-35B-A3B`):** `reasoning_effort` (`off`/`none`, `low`, `high`, `xhigh`), `preserve_thinking`, opsiyonel model alias'ları (`qwen4-35b-a3b:low`, `:high`, `:xhigh`, `:off`) ve istemci elle ezmediyse Qwen4'ün resmi sampling parametrelerini otomatik uygular.
- **Benchmark:** Canlı çalıştırdığımız modellerin hızı, kodlama puanı ve CU maliyeti [docs/benchmarks.md](docs/benchmarks.md) dosyasında (İngilizce).
- **Herhangi Bir GGUF Modeli:** CLI bayrakları veya `.env` ile Llama, DeepSeek, Gemma, Mistral ya da Qwen3/4 GGUF modellerini tek komutla çalıştırabilirsiniz.

---

## Gereksinimler

- **Linux veya macOS**, `ssh` istemcisi ve bir SSH anahtarı (ör. `~/.ssh/id_ed25519`, yoksa `ssh-keygen -t ed25519` ile oluşturabilirsiniz).
- [`uv`](https://docs.astral.sh/uv/) ve **Python 3.15+** (yoksa `uv` kendisi indirir).
- Resmi **[`google-colab-cli`](https://github.com/googlecolab/google-colab-cli)** (`uv tool install google-colab-cli==0.8.1`; colab-serve bu sürümle denendi) ve GPU kredisi bulunan bir Google Colab hesabı (Colab Pro / Google AI Pro / Ultra).
- Colab API'si açık bir **Google Cloud projesi**. Ücretsizdir, faturalama hesabı gerekmez; Hızlı Başlangıç'ın 3. adımında kurulur.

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

### 3. Tek Seferlik Google Cloud Projesi

colab-serve GPU'ları resmî [Colab API](https://developers.google.com/colab/api/reference/rest)'siyle ister; bu API bir Google Cloud projesi gerektirir. Proje yoksa colab-serve GPU istemez.

1. Colab'da kullandığınız Google hesabıyla [bir proje oluşturun](https://console.cloud.google.com/projectcreate). Faturalama hesabı gerekmez.
2. Proje seçiliyken [Colab API sayfasını](https://console.cloud.google.com/apis/library/colaboratory.googleapis.com) açıp **Enable** (Etkinleştir) düğmesine basın.
3. Projenin görünen adını değil, **kimliğini** (Project ID) `colab-serve` klasöründeki `.env` dosyasına yazın:

```bash
COLAB_SERVE_GOOGLE_CLOUD_PROJECT=proje-kimliginiz
```

### 4. Ortam Kontrolü

```bash
uv run colab-serve check
```

Bu komut oturumlarınızı Colab API'sine de sorar. GPU açmaz.

Arka plan servisi (6. adım) zaten kuruluysa önce `uv run colab-serve service restart` çalıştırın: çalışan servis `.env` değişikliklerini görmez.

### 5. Yerel OpenAI Proxy'yi Başlatma

**Varsayılan hazır profil (`Qwen4-35B-A3B`):**

```bash
uv run colab-serve serve
```

**9 hazır açık kaynak model preset'inden herhangi birini seçme:**

```bash
# Tüm 9 hazır preset'i ve uyumlu Colab GPU katmanlarını listele
uv run colab-serve presets

# Kredi harcamadan önce otomatik GPU yönlendirme matrisini önizle
uv run colab-serve plan --preset nemotron-cascade-3-30b
uv run colab-serve plan --preset gemma-4-26b-a4b

# Model-duyarlı otomatik GPU ölçekleme ile başlat
uv run colab-serve serve --preset glm-4.7-flash
uv run colab-serve serve --preset nemotron-cascade-3-30b
uv run colab-serve serve --preset muse-glimmer-1.5-30b
```

**Veya herhangi bir özel Hugging Face GGUF modeli (boyut ve quant'tan GPU katmanını otomatik çıkarır):**

```bash
uv run colab-serve serve \
  --hf-repo bartowski/Llama-3.3-70B-Instruct-GGUF \
  --model-id llama-3.3-70b \
  --quant Q4_K_M \
  --no-reasoning
```

OpenAI-uyumlu API artık `http://127.0.0.1:8000/v1` adresinde hazırdır.

### 6. Bilgisayar Açılışında Otomatik Başlatma (Arka Plan Servisi)

Yerel proxy'nin bilgisayar her açıldığında otomatik başlamasını sağlayabilirsiniz (Linux `systemd --user` & macOS `launchd`) — **boşta dururken sıfır Colab kredisi harcar**:

```bash
# Arka plan servisi olarak kur ve başlat (--preset, --idle-timeout vb. bayrakları destekler)
uv run colab-serve service install

# Servis ve /health durumunu kontrol et
uv run colab-serve service status

# Logları canlı izle
uv run colab-serve service logs -f

# Servisi yeniden başlat veya kaldır
uv run colab-serve service restart
uv run colab-serve service uninstall
```

`service install`, o anki ortamdaki model ayarlarını da servise aktarır, örneğin `COLAB_SERVE_PRESET`. `COLAB_SERVE_HF_TOKEN` kopyalanmaz; onu `.env` dosyasına yazın. Servis zaten çalışıyorsa yeniden kurduktan sonra `service restart` çalıştırın.

Servis durdurulunca süren yanıtlara bitmeleri için en çok 30 saniye verilir, GPU bekleyen istekler `503` alır ve Colab oturumu kapatılır. Bu en çok yaklaşık 40 saniye sürer. Colab bu sürede yanıt vermezse günlükte oturumun adı yazar; `colab-serve stop --force-colab` onu kapatır.

colab-serve çökerse ya da elektrik kesilirse Colab oturumu açık kalabilir. Yeniden başlayan colab-serve ikinci bir GPU istemeden ona bağlanır; oturum güncel ayarlara uymuyorsa kapatır. Yalnızca kendi kaydettiği oturumlara dokunur; not defterlerine ve elle açtığınız oturumlara dokunmaz. `colab-serve service restart` olağan bir durdurmadır, GPU'yu da kapatır.

---

## Hazır Model Preset'leri ve Otomatik GPU Katman Seçimi

`colab-serve`, her modelin **4-bit ağırlık boyutu**, **aktif MoE/Dense parametre sayısı (bellek bant genişliği)** ve **KV-cache maliyetine** göre uyumlu Colab GPU'larını (`T4 16GB`, `L4 24GB`, `A100 40/80GB`, `G4 96GB`) otomatik hesaplar:

| Preset | Mimari | 4-bit Boyut | Uyumlu Colab GPU'ları | Düşünme | Hugging Face Repo |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `qwen4-35b-a3b` *(varsayılan)* | 35B MoE + 20B Engram (3.8B aktif) | ~18 GB (+12 GB) | `L4 → A100 → G4` | `off/low/high/xhigh` | `unsloth/Qwen4-35B-A3B-GGUF` |
| `nemotron-cascade-3-30b` | 31.6B MoE (3B aktif) | ~22.8 GB (L4'te 16.7 GB) | `L4 → A100 → G4` | `off/high` | `mradermacher/Nemotron-Labs-Cascade-3-30B-A3B-i1-GGUF` |
| `muse-glimmer-1.5-30b` | 27.9B Dense | ~14.6 GB | `L4 → A100 → G4` | `low/medium/high/xhigh` | `meta-models/Muse-Glimmer-1.5-30B-GGUF` |
| `qwen3.6-35b-a3b` | 35B MoE (3B aktif) | ~19 GB | `A100 → G4` | `off/low/high` | `unsloth/Qwen3.6-35B-A3B-GGUF` |
| `qwen3-coder-30b` | 30.5B MoE (3.3B aktif) | ~17.5 GB | `A100 → G4` | kapalı | `unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF` |
| `glm-4.7-flash` | 30B MoE (3B aktif) | ~17.5 GB | `A100 → G4` | `off/low/high` | `unsloth/GLM-4.7-Flash-GGUF` |
| `gemma-4-26b-a4b` | 26B MoE (4B aktif) | ~16 GB | `A100 → G4` | `off/low/high` | `unsloth/gemma-4-26B-A4B-it-GGUF` |
| `gemma-4-31b` | 31B Dense | ~18.5 GB | `A100 → G4` | `off/low/high` | `unsloth/gemma-4-31B-it-GGUF` |
| `gemma-4-12b` | 12B Dense | ~7.5 GB | `T4 → L4 → A100 → G4` | `off/low/high` | `unsloth/gemma-4-12b-it-GGUF` |

`gemma-4-12b` T4'te de çalışır. Önce L4 ister, T4'ü yalnızca L4 yoksa kullanır.

`nemotron-cascade-3-30b` modelinde düşünme yalnızca açılıp kapatılabilir: `off` dışındaki her düzey `high` sayılır. `muse-glimmer-1.5-30b` modelinde düşünme kapatılamaz: `off`, `low` sayılır.

### Düşünme Sınırı

Düşünme varsayılan olarak **16.384 token** sonra durur; böylece sonsuz bir döngü bütün context'i doldurmak yerine birkaç dakikada biter. Model kısa bir kapanış cümlesi alır ve yanıtını yazar. `max_tokens` değişmez; düşünme ile yanıtın toplamını sınırlamayı sürdürür, bu yüzden düşünme sınırından büyük olmalıdır. `examples/` içindeki dosyalar yanıta 4.096 token bırakır.

- **Tek istek için:** `reasoning_budget` alanına token sayısını yazın. `-1` sınırı kaldırır, `0` düşünmeyi atlar. `max_thinking_tokens`, `thinking_budget_tokens`, `reasoning_budget_tokens` ve `thinking.budget_tokens` adları da çalışır.
- **Bütün istekler için:** `COLAB_SERVE_DEFAULT_REASONING_BUDGET`; `-1` sınırsız demektir.
- **Kendi kapanış cümleniz:** `reasoning_budget_message`.

Varsayılan sınır, `grammar` içeren isteklere eklenmez, çünkü llama.cpp ikisini birlikte kullanamıyor. Sınır her düşünme bloğu için ayrı sayılır; yeniden düşünmeye başlayan model yeni bir sınır alır. Temmuz 2026'dan eski llama.cpp sürümleri sınırı yok sayar.

---

## Harness Entegrasyonu

- **OpenCode:** [`examples/opencode.json`](examples/opencode.json) dosyasını OpenCode yapılandırmanıza ekleyin.
- **Pi:** [`examples/pi-models.json`](examples/pi-models.json) dosyasını Pi model yapılandırmanıza ekleyin.
- **Claude Code:** [`examples/claude-code.md`](examples/claude-code.md) dosyasındaki gibi başlatın (İngilizce). `/v1/messages` ucunu kullanır.
- **Codex CLI:** [`examples/codex.toml`](examples/codex.toml) dosyasını Codex yapılandırmanıza ekleyin. `/v1/responses` ucunu kullanır.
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

# Acil temizlik: colab-serve'in kaydettiği bütün oturumları kapat, ardından `colab stop --all` çalıştır;
# bu ikincisi `colab` ile elle açtıklarınızı da kapatır
uv run colab-serve stop --force-colab
```

### Yönetim HTTP Uçları

| Uç | Metod | Açıklama |
| :--- | :---: | :--- |
| `/health` | `GET` | Hafif proxy ve oturum durumu, ayrıca [açılışın hangi aşamada olduğu](#açılışı-izleme). API anahtarı istemez |
| `/admin/status` | `GET` | Aktif GPU, VRAM, slotlar, llama.cpp sürümü, soğuk başlatma süreleri, CU geçmişi, [hız ve önbellek isabeti](#hız-ve-istem-önbelleği) |
| `/admin/prewarm` | `POST` | İlk istekten önce GPU açar, örneğin `{"agents": 8, "context": 65536}`. `agents`, L4'ün slotlarından çoksa önce daha büyük GPU istenir. Çalışan GPU olduğu gibi kalır |
| `/admin/shutdown` | `POST` | Aktif Colab VM'ini anında kapat |

### Açılışı İzleme

GPU açılırken `/health`, `/admin/status` ve `colab-serve status` çıktısında `startup_phase` alanı bulunur. Diğer zamanlarda değeri `null`'dır.

```json
"startup_phase": {
  "phase": "downloading_model",
  "phase_seconds": 41.2,
  "total_seconds": 95.0,
  "tier": "A100",
  "unavailable_tiers": ["L4"]
}
```

`unavailable_tiers`, bu açılışta Colab'ın vermediği GPU'ları listeler. `phase_seconds` olağan süreyi çok aştıysa açılış büyük olasılıkla takılmıştır:

| `phase` | Ne oluyor | Olağan süre |
| :--- | :--- | :--- |
| `checking_sessions` | Önceki çalıştırmadan kalan oturum aranıyor | kısa |
| `allocating_vm` | Colab'dan GPU isteniyor | sonraki aşamayla birlikte yaklaşık 40 sn; GPU başına en çok 3 dakika |
| `connecting_vm` | Kurulum betiği yüklenip başlatılıyor | yukarıda |
| `installing_llama_cpp` | llama.cpp kuruluyor | 10 sn |
| `downloading_model` | Model indiriliyor | 45–95 sn |
| `loading_model` | Model GPU belleğine yükleniyor | 10–35 sn |
| `opening_tunnel` | SSH tüneli kuruluyor, gerekirse yeniden deneniyor | 5–20 sn; yeniden denemelerle en çok 2 dakika |
| `cleaning_up` | Kullanılmayacak makine durduruluyor | kısa |

Süreler 15–20 GB'lık modellerle yapılan birkaç açılıştan alındı. Büyük modellerde uzar.

### Hız ve İstem Önbelleği

GPU çalışırken `colab-serve status` ve `/admin/status`, `active_session` içinde slotların ne yaptığını ve son yanıtların hızını gösterir:

```json
"slots": [
  {"id": 0, "busy": true, "context_tokens": 32929, "cached_tokens": 11032, "processed_tokens": 222,
   "generated_tokens": 21675, "tokens_per_second": 41.0}
],
"recent_requests": {"count": 2, "tokens_per_second": 33.3, "prompt_tokens_per_second": 305.5, "cache_hit_percent": 90.0}
```

- **`slots`** o anki durumdur. `tokens_per_second`, bir önceki sorgudan bu yana ortalamadır; görmek için komutu iki kez çalıştırın. Beklediğinizden çok daha fazla token üretmiş bir slot döngüye girmiş olabilir. GPU 2 saniyede yanıt vermezse `slots` `null` olur.
- **`recent_requests`** bu GPU'nun son 20 yanıtını özetler. Hız, tek bir isteğin gördüğü hızdır; bütün slotların toplamı değildir. `cache_hit_percent`, istemlerin yeniden okunması gerekmeyen bölümüdür. Düşükse uzun konuşmalar yavaşlar.

Günlükte her yanıt için bir satır bulunur. `first_token`, GPU'yu beklemeyi de içerir:

```text
Request finished: generated=101 speed=50.0 tok/s prompt=11254 cached=98% first_token=3.2s
```

Durum sorgusu boştaki GPU'yu açık tutmaz.

### GPU Açılırken Akış

GPU'nun açılması dakikalar sürer. `"stream": true` ile gelen istekte, her 10 saniyelik sessizlikten sonra istemciye bir SSE yorumu (`: keepalive`) gider ve bağlantı zaman aşımına uğramaz. SSE istemcileri bu satırı atlar.

İlk yorum yanıtı 200 koduyla başlatır. Bundan sonra GPU alınamazsa hata akışın içinde gelir: `data: {"error": {"message": "503 ...", "code": 503, ...}}`. OpenAI kütüphaneleri bu durumda akış okunurken `APIError` atar ve yeniden denemez; betikler hatayı orada yakalamalıdır. `COLAB_SERVE_SSE_KEEPALIVE_SECONDS=0` yorumları kapatır; o zaman yanıt başlamadan önceki hatalar her zaman normal HTTP koduyla gelir.

GPU bağlantısı yanıtın ortasında koparsa akış aynı türde, `502` kodlu bir hata olayıyla biter. O ana kadar gelen bölüm eksiktir. colab-serve isteği yeniden göndermez, ama bazı istemciler bunu kendiliğinden yapar.

`/v1/messages` ve `/v1/responses` aynı işi kendi istemcilerinin anladığı biçimde yapar:

| | `/v1/messages` | `/v1/responses` |
| :--- | :--- | :--- |
| Her 10 saniyelik sessizlikte | `event: ping` | `event: keepalive` |
| Akış içindeki hata | `event: error` | `event: response.failed` |

İkisini de `llama-server` kendisi yanıtlar; bunun için 2026-10-31 ya da sonrasından bir llama.cpp sürümü gerekir. `COLAB_SERVE_API_KEY` ayarlıysa bütün uçlar anahtarı `Authorization: Bearer` ya da `x-api-key` olarak kabul eder. Token sayma ucu (`/v1/messages/count_tokens`) yoktur, çünkü saymak için GPU açmak gerekirdi.

### İstemci Bağlantıyı Kapatınca

İstemcisi kopan istek, `"stream": true` olsun ya da olmasın, hemen sayılmaz olur: sıradan çıkar ya da modele giden bağlantısı kapatılır. Bekleyen başka istek yoksa yeni GPU istenmez. Colab'dan istenmiş GPU'nun açılışı ise sürer; yeniden denediğinizde hazır olur, kimse kullanmazsa boşta kalma süresi dolunca kapanır. `/admin/prewarm` çağrısı bağlantı kopsa da devam eder.

---

## Yapılandırma

`.env.example` dosyasını `.env` olarak kopyalayıp düzenleyebilir veya `COLAB_SERVE_*` ortam değişkenlerini kullanabilirsiniz. Bütün seçenekler [`.env.example`](.env.example) dosyasındadır.

`serve` ve `plan` için öncelik sırası: komut satırı bayrağı, ortam değişkeni, `.env`, hazır ayar. Komut satırındaki `--preset`, ortamda ya da `.env`'de yazılı model deposunun ve adının da yerine geçer.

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
