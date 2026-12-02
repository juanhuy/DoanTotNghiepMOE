# Sổ tay Tổng hợp Bảo vệ Đồ án: MoE-TierEngine (Từ A đến Z)

> **Dùng cho cả 2 thành viên (testbed `i5` và `i7`).**  
> Tài liệu này gom toàn bộ mạch kiến thức của đồ án thành một câu chuyện liền mạch từ đầu đến cuối: **bài toán → toán học & lý thuyết → kiến trúc hệ thống → thuật toán & lý do thiết kế → phương pháp đo → toàn bộ số liệu chuẩn → chiến thuật trả lời hội đồng**.  
> Mọi số liệu đều được đối chiếu trực tiếp với báo cáo cuối trước phản biện (`baocao/lan2/latex/`) và các hồ sơ P1/P2.

---

## Mục lục

1. [Bức tranh tổng thể & Bài toán nghiên cứu](#1-bức-tranh-tổng-thể--bài-toán-nghiên-cứu)
2. [Lý thuyết & Toán học cốt lõi (từ đầu đến cuối)](#2-lý-thuyết--toán-học-cốt-lõi-từ-đầu-đến-cuối)
3. [Kiến trúc hệ thống & Đường đi của một request](#3-kiến-trúc-hệ-thống--đường-đi-của-một-request)
4. [Các quyết định thiết kế & Tại sao lại làm như vậy](#4-các-quyết-định-thiết-kế--tại-sao-lại-làm-như-vậy)
5. [Phương pháp kiểm chứng tính đúng & đo lường khoa học](#5-phương-pháp-kiểm-chứng-tính-đúng--đo-lường-khoa-học)
6. [Tổng hợp toàn bộ kết quả thực nghiệm (i5 & i7)](#6-tổng-hợp-toàn-bộ-kết-quả-thực-nghiệm-i5--i7)
7. [Giới hạn, hướng phát triển & Chiến thuật bảo vệ cho nhóm 2 người](#7-giới-hạn-hướng-phát-triển--chiến-thuật-bảo-vệ-cho-nhóm-2-người)

---

## 1. Bức tranh tổng thể & Bài toán nghiên cứu

### 1.1. Vấn đề cần giải quyết
Các mô hình ngôn ngữ lớn (LLM) kiến trúc **Mixture-of-Experts (MoE)** có hàng chục tỷ tham số nhưng mỗi token chỉ kích hoạt một phần nhỏ tham số. Ví dụ hai mô hình dùng trong đồ án:
- **OLMoE-1B-7B-0924-Instruct:** tổng ~7 tỷ tham số (checkpoint INT8 ~7 GB), mỗi token chỉ tính ~1 tỷ tham số.
- **Qwen3-30B-A3B:** tổng ~30 tỷ tham số (checkpoint INT8 ~30 GB), mỗi token chỉ tính ~3 tỷ tham số.

**Nghịch lý phần cứng:** Về mặt *tính toán*, laptop cá nhân (16 GB RAM, GPU 4–8 GB VRAM) đủ sức tính 1–3 tỷ tham số mỗi token. Nhưng về mặt *bộ nhớ*, toàn bộ 30 GB trọng số không nhét vừa 16 GB RAM (chứ chưa nói 4–8 GB VRAM), vì token tiếp theo có thể gọi bất kỳ expert nào trong kho. Nếu nạp hết lên RAM → hệ điều hành giết tiến trình vì hết bộ nhớ (**OOM kill**).

### 1.2. Ý tưởng cốt lõi của MoE-TierEngine
Thay vì nạp toàn bộ mô hình vào RAM, **MoE-TierEngine** quản lý từng **expert** như một đơn vị dữ liệu độc lập trên 3 tầng bộ nhớ:

```
  [Tầng 1: GPU VRAM]   Nhanh nhất, nhỏ nhất (4 GB trên i5 / 8 GB trên i7)
          ▲
          │  (Nạp sẵn expert nóng hoặc dense; tính trực tiếp tại GPU)
  [Tầng 2: RAM Cache]  Trung bình (ví dụ 64 MiB/lớp), có giới hạn cứng + RAM guard
          ▲
          │  (Chỉ đọc khi cache miss; đẩy expert ít dùng ra khi đầy)
  [Tầng 3: NVMe SSD]   Lớn nhất, chậm nhất (chứa toàn bộ checkpoint safetensors)
```

### 1.3. Ba đóng góp chính có số đo của đồ án
1. **Engine suy luận MoE viết bằng Rust tính đúng:** Khớp **100% top-1** với Hugging Face Transformers trên cả OLMoE (186/186 vị trí) và Qwen3 (159/159 vị trí), phân kỳ KL cỡ $10^{-11}$ nat.
2. **Làm rõ vai trò của VRAM cho MoE:**
   - Dùng VRAM chỉ làm *kho chứa* expert rồi chép về CPU tính → **chậm hơn tắt hẳn tầng VRAM ở 8/8 so sánh** trên cả i5 và i7 (nghẽn PCIe: chép 33–41 GiB/request).
   - Tính expert **ngay tại VRAM** bằng kernel CUDA INT8 → **nhanh hơn 8/8** trên cả hai máy.
   - Khi phần dense không vừa VRAM (Qwen3 trên GPU 4 GB), **để dense ở CPU và nhường toàn bộ VRAM cho pool expert đặt theo tần suất** → **nhanh hơn CPU-only 16/16** trên cả i5 (+42% tốc độ sinh) và i7 (+95% tốc độ sinh).
3. **Chạy ổn định mô hình lớn gấp đôi RAM dưới trần cứng:** Qwen3-30B-A3B (30 GB) chạy 32/32 request dưới trần cgroup **8–10 GiB** trên cả hai máy, bộ nhớ ẩn danh ổn định ~5,7 GiB, **0 OOM, 0 swap**.

### 1.4. Tại sao chọn Rust? Khác gì `llama.cpp`?
- **Tại sao Rust (không phải Python hay C++):**
  - Python quá chậm cho vòng lặp nhân ma trận và khó kiểm soát chính xác từng MiB RAM (GC, object overhead).
  - C++ nhanh nhưng dễ lỗi bộ nhớ (use-after-free, data race) khi quản lý nhiều buffer sống lâu và đa luồng.
  - Rust nhanh ngang C++, kiểm tra an toàn bộ nhớ ngay lúc biên dịch (ownership/borrowing), vẫn hỗ trợ AVX2/FMA SIMD và FFI gọi CUDA driver/cuBLAS/NVRTC qua `dlopen` (phần `unsafe` được cô lập trong các module GPU/SIMD).
- **Khác gì `llama.cpp`:** `llama.cpp` là hệ thống lớn, chủ yếu offload theo *số lớp* (N lớp lên GPU) hoặc đẩy toàn bộ expert sang CPU và dựa vào `mmap` + page cache của hệ điều hành. MoE-TierEngine tập trung quản lý **từng expert riêng lẻ** theo ngân sách byte/lớp, chính sách cache riêng, pool VRAM tính tại chỗ và **đo đối chứng khoa học từng quyết định thiết kế**. Đồ án không nhằm thay thế `llama.cpp` mà trả lời câu hỏi nghiên cứu về chi phí di chuyển expert.

---

## 2. Lý thuyết & Toán học cốt lõi (từ đầu đến cuối)

### 2.1. Mô hình sinh tự hồi quy: Prefill vs Decode
Một LLM nhận chuỗi token đầu vào $(x_1, x_2, \dots, x_n)$ và sinh từng token mới bằng cách tính phân phối xác suất trên toàn bộ từ vựng kích thước $V$:
$$P(x_{t+1} \mid x_1, \dots, x_t) = \text{softmax}(z_t), \quad z_t \in \mathbb{R}^V$$
Trong đó $z_t$ là vector **logits** (điểm thô trước softmax). Với **giải mã tham lam (greedy decoding)** dùng trong mọi benchmark của đồ án:
$$x_{t+1} = \arg\max_{v \in \{1,\dots,V\}} z_t[v]$$

Quá trình sinh gồm 2 pha khác hẳn nhau về bản chất phần cứng:

| Đặc điểm | **Prefill** (xử lý prompt ban đầu) | **Decode** (sinh từng token mới) |
| --- | --- | --- |
| Đầu vào | Cả $n$ token cùng lúc (ma trận $n \times d$) | Đúng **1 token** mỗi bước (vector $1 \times d$) |
| Phép toán chính | Nhân ma trận–ma trận (**GEMM**) | Nhân ma trận–vector (**GEMV**) |
| Tái sử dụng trọng số | 1 byte trọng số đọc lên dùng cho $n$ token | 1 byte trọng số đọc lên chỉ dùng cho **1 phép nhân–cộng** |
| Cường độ tính toán | Cao (tỉ lệ với $n$) | Rất thấp (~2 FLOP/byte với INT8, ~0,5 FLOP/byte với FP32) |
| Nút thắt (Roofline) | Thường nghiêng về **tính toán (compute-bound)** | **Băng thông bộ nhớ / I/O (memory/I/O-bound)** |
| Chỉ số đo | **TTFT** (Time To First Token) | **Decode throughput** (tok/s) |

**Tại sao Decode chậm hơn Prefill rất nhiều (tính trên mỗi token)?**  
Theo mô hình **Roofline**: hiệu năng thực tế bị chặn bởi $\min(\text{Peak FLOP/s},\ \text{Bandwidth} \times \text{Arithmetic Intensity})$. Ở pha Decode, CPU/GPU phải đọc hàng trăm MB đến hàng GB trọng số chỉ để tính cho 1 vector duy nhất → phần lớn thời gian bộ xử lý ngồi chờ dữ liệu chạy từ SSD/RAM vào thanh ghi.

---

### 2.2. Kiến trúc Transformer trong đồ án
Mỗi token ban đầu là một ID nguyên, tra bảng **Embedding** ra vector $x \in \mathbb{R}^d$ ($d = 2048$). Vector này đi qua $L$ lớp Transformer liên tiếp ($L = 16$ với OLMoE, $L = 48$ với Qwen3). Mỗi lớp gồm 2 khối có kết nối tắt (residual connection):
$$x' = x + \text{Attention}(\text{RMSNorm}(x))$$
$$x_{\text{out}} = x' + \text{MoE}(\text{RMSNorm}(x'))$$
Sau lớp cuối cùng: $\text{RMSNorm}(x)$ rồi nhân với ma trận **LM Head** ($V \times d$) để ra logits $z \in \mathbb{R}^V$.

#### a) RMSNorm (Root Mean Square Normalization)
Giữ độ lớn vector ổn định qua nhiều lớp mà không cần trừ trung bình như LayerNorm:
$$\text{RMSNorm}(x)_i = \frac{x_i}{\sqrt{\frac{1}{d}\sum_{j=1}^{d} x_j^2 + \varepsilon}} \cdot \gamma_i$$
- $\gamma \in \mathbb{R}^d$ là trọng số học được, $\varepsilon$ rất nhỏ (ví dụ $10^{-5}$ hoặc $10^{-6}$) tránh chia 0.
- *Trong code:* cả OLMoE và Qwen3 còn dùng **QK-Norm** (chuẩn hóa $Q$ và $K$ trước khi tính attention) để tránh logits attention bùng nổ.

#### b) RoPE (Rotary Position Embedding)
Transformer tự nó không biết thứ tự từ. RoPE mã hóa vị trí $p$ của token bằng cách **xoay từng cặp chiều** $(u_{2j}, u_{2j+1})$ của vector $Q$ và $K$ một góc $p \cdot \theta_j$:
$$\begin{pmatrix} u'_{2j} \\ u'_{2j+1} \end{pmatrix} = \begin{pmatrix} \cos(p\theta_j) & -\sin(p\theta_j) \\ \sin(p\theta_j) & \cos(p\theta_j) \end{pmatrix} \begin{pmatrix} u_{2j} \\ u_{2j+1} \end{pmatrix}$$
- *Tính chất hay:* Tích vô hướng $\langle Q_p, K_q \rangle$ chỉ phụ thuộc vào **khoảng cách tương đối** $(p - q)$.
- *Trong code:* Engine tính trước bảng `sin`/`cos` cho mọi vị trí trong cửa sổ ngữ cảnh (512 token) để không phải gọi `powf`/`sin`/`cos` lặp lại mỗi bước.

#### c) Causal Self-Attention, Online Softmax và GQA
Từ đầu vào đã chuẩn hóa, nhân 3 ma trận chiếu $W_Q, W_K, W_V$ để tạo Query ($Q$), Key ($K$), Value ($V$). Với vị trí hiện tại $t$, token chỉ được nhìn các token từ $1$ đến $t$ (causal mask):
$$\text{score}_j = \frac{Q_t \cdot K_j}{\sqrt{d_h}}, \quad \alpha_j = \frac{e^{\text{score}_j - m}}{\sum_{i=1}^{t} e^{\text{score}_i - m}}, \quad \text{out} = \sum_{j=1}^{t} \alpha_j V_j$$
- **Tại sao trừ $m = \max_i \text{score}_i$?** Nếu không trừ, $e^{\text{score}}$ dễ tràn thành `inf` (overflow) trong FP32; trừ $m$ không đổi kết quả toán học nhưng giữ mọi số mũ $\le 0$ (**softmax ổn định số học**).
- **Online Softmax:** Engine tính attention trong một lượt duyệt $j = 1 \dots t$ bằng cách cập nhật dần giá trị max $m$, mẫu số $s$ và vector đầu ra mà không cần cấp phát mảng điểm số kích thước $t$.
- **GQA (Grouped-Query Attention):** Thay vì mỗi đầu Query có riêng 1 đầu Key/Value (MHA — như OLMoE: 16Q / 16KV), Qwen3 cho **8 đầu Query dùng chung 1 đầu KV** (32Q / 4KV). Điều này giảm dung lượng KV cache đi 8 lần so với MHA cùng số đầu Q.

#### d) KV Cache: Tại sao cần và tốn bao nhiêu RAM?
Khi sinh token thứ $t$, $K_1 \dots K_{t-1}$ và $V_1 \dots V_{t-1}$ của các token cũ **không thay đổi**. Nếu không lưu lại, mỗi bước phải tính lại từ đầu ($O(t^2)$). Lưu lại vào **KV cache** giúp mỗi bước decode chỉ tính $K_t, V_t$ mới và nối vào cuối ($O(t)$).

Công thức dung lượng KV cache cho $T$ token ở độ chính xác FP32 (4 byte/phần tử):
$$\text{KV}_{\text{bytes}} = 2 \times L \times T \times h_{kv} \times d_h \times 4$$
*(Hệ số 2 là cho K và V).*
- **OLMoE** ($L=16, h_{kv}=16, d_h=128$): $2 \times 16 \times 16 \times 128 \times 4 = \mathbf{256\text{ KiB/token}}$ → 512 token tốn **128 MiB**.
- **Qwen3** ($L=48, h_{kv}=4, d_h=128$): $2 \times 48 \times 4 \times 128 \times 4 = \mathbf{192\text{ KiB/token}}$ → 512 token tốn **96 MiB** (nhờ GQA, dù nhiều gấp 3 lần số lớp nhưng KV cache lại nhỏ hơn OLMoE!).

---

### 2.3. Mixture-of-Experts (MoE): Router, Top-k và SwiGLU
Trong Transformer thường (dense), mỗi lớp có đúng 1 mạng FFN khổng lồ chạy cho mọi token. Trong **MoE**, mạng FFN đó được thay bằng $E$ mạng con nhỏ hơn gọi là **expert** ($E = 64$ hoặc $128$) và một bộ định tuyến (**Router**, ma trận $W_r \in \mathbb{R}^{E \times d}$):

1. **Tính điểm định tuyến và chọn Top-$k$** ($k = 8$):
   $$p = \text{softmax}(W_r \cdot x) \in \mathbb{R}^E, \quad S = \text{TopK}(p, k)$$
   *(Với Qwen3, sau khi lấy top-8, trọng số $g_e$ được chuẩn hóa lại để $\sum_{e \in S} g_e = 1$; OLMoE giữ nguyên xác suất softmax không chuẩn hóa lại).*
2. **Mỗi expert được chọn tính hàm SwiGLU:** gồm 3 ma trận $W_{\text{gate}} \in \mathbb{R}^{m \times d}$, $W_{\text{up}} \in \mathbb{R}^{m \times d}$, $W_{\text{down}} \in \mathbb{R}^{d \times m}$:
   $$\text{Expert}_e(x) = W_{\text{down}}^{(e)} \Big( \text{SiLU}(W_{\text{gate}}^{(e)} x) \odot (W_{\text{up}}^{(e)} x) \Big)$$
   trong đó $\text{SiLU}(u) = \frac{u}{1 + e^{-u}}$ và $\odot$ là nhân từng phần tử.
3. **Tổng hợp có trọng số:**
   $$y = \sum_{e \in S} g_e \cdot \text{Expert}_e(x)$$
   *(Engine luôn cộng theo **thứ tự cố định** của tập top-k để đảm bảo kết quả tất định — deterministic, vì cộng số thực dấu phẩy động không có tính kết hợp: $(a+b)+c \ne a+(b+c)$).*

#### Bảng so sánh hai mô hình trong đồ án

| Thông số | OLMoE-1B-7B (`7f1c97f`) | Qwen3-30B-A3B (`ad44e77`) | Ý nghĩa thực tế |
| --- | --- | --- | --- |
| Số lớp ($L$) | 16 | 48 | Qwen3 sâu gấp 3 lần |
| Chiều ẩn ($d$) | 2 048 | 2 048 | Bằng nhau |
| Chiều trung gian expert ($m$) | 1 024 | 768 | 1 expert Qwen3 nhỏ hơn 1 expert OLMoE |
| Số expert / lớp ($E$) | 64 (tổng **1 024**) | 128 (tổng **6 144**) | Qwen3 nhiều gấp 6 lần số expert |
| Expert kích hoạt / token ($k$) | 8 | 8 | Mỗi token gọi $8 \times 16 = 128$ (OLMoE) hoặc $8 \times 48 = 384$ (Qwen3) lượt expert |
| Attention heads ($h / h_{kv}$) | 16 / 16 (MHA) | 32 / 4 (GQA) | Qwen3 tiết kiệm KV cache |
| Kích thước từ vựng ($V$) | 50 304 | 151 936 | Bảng Embedding + LM Head của Qwen3 rất lớn |
| QK-Norm | Trên toàn vector | Theo từng đầu (per-head) | Khác biệt cài đặt phải khớp để đúng logits |
| Chuẩn hóa lại trọng số Top-$k$ | Không | Có (`norm_topk_prob`) | Khác biệt cài đặt phải khớp để đúng logits |
| Kích thước 1 expert INT8 | ~6,02 MiB | ~4,52 MiB | $3 \times d \times m$ byte trọng số + hệ số scale FP32 |
| Tổng checkpoint INT8 | **~7 GB** | **~30 GB** | Qwen3 lớn gần gấp đôi 16 GB RAM |
| Dense FP32 / BF16 | ~1,4 GB (FP32) | ~4,9 GB (FP32) / ~2,29 GiB (BF16) | Dense FP32 của Qwen3 **không vừa** GTX 1650 4 GB |

---

### 2.4. Lượng tử hóa INT8 theo hàng & Lý do bỏ INT4
#### a) Lượng tử hóa đối xứng theo hàng (Per-row Symmetric INT8)
Trọng số gốc lưu ở dạng **BF16** (2 byte/số). Với mỗi hàng $w \in \mathbb{R}^C$ của ma trận expert, ta tìm hệ số tỉ lệ:
$$s = \frac{\max_j |w_j|}{127}, \quad q_j = \text{round}\!\left(\frac{w_j}{s}\right) \in [-127, 127] \quad (\text{1 byte } \texttt{i8})$$
Khi tính tích vô hướng giữa hàng trọng số $w$ và vector đầu vào $x$ (FP32):
$$w \cdot x \approx s \cdot \sum_{j=1}^{C} \text{float}(q_j) \cdot x_j$$
- **Lợi ích:** Giảm gần **50% dung lượng** trên đĩa, RAM và VRAM (từ 2 byte xuống ~1 byte/tham số), đồng nghĩa giảm một nửa dữ liệu phải đọc từ SSD.
- **Gộp tensor (`merged_weight`):** `tools/prepare_olmoe.py` nối 3 ma trận `gate_proj`, `up_proj`, `down_proj` của cùng 1 expert thành **1 khối byte liên tục**. Khi miss, engine chỉ cần 1 lệnh đọc file (`pread`) duy nhất cho cả expert.
- **Giữ dense ở BF16:** Phần dense chiếm tỷ lệ nhỏ nhưng ảnh hưởng trực tiếp tới mọi token (attention, router, LM head), nên không lượng tử hóa dense.

#### b) Đo độ lệch chất lượng bằng KL Divergence và Top-1
Để đo phân phối xác suất $Q$ (engine INT8) lệch bao nhiêu so với $P$ (Transformers BF16 gốc):
$$D_{\text{KL}}(P \parallel Q) = \sum_{v=1}^{V} P(v) \ln \frac{P(v)}{Q(v)} \quad (\text{đơn vị: nat})$$
Kết quả đo trên 345 vị trí (6 chuỗi): **KL trung bình ~0,008 nat**, **Top-1 trùng 98,7% (Qwen3) và 98,9% (OLMoE)**. Cả 4/345 vị trí đổi top-1 đều là chỗ 2 từ đứng đầu gần hòa nhau (chênh 0,004–0,19 logit).

#### c) Tại sao đồ án KHÔNG chọn hướng INT4?
INT4 giảm thêm một nửa dữ liệu đọc, nhưng làm sai lệch phân phối logits mạnh hơn hẳn INT8 và đòi hỏi cả một vòng đánh giá chất lượng học thuật riêng (perplexity, benchmark tác vụ). Mục tiêu đồ án là chạy mô hình lớn **giữ nguyên chất lượng gần như tuyệt đối** trên phần cứng hạn chế — nên nhóm quyết định **dừng hướng INT4** (23/11) và chọn giảm I/O bằng cách **không làm đổi đầu ra**: đưa expert hay dùng lên pool VRAM (văn bản khớp 16/16 với CPU).

---

## 3. Kiến trúc hệ thống & Đường đi của một request

### 3.1. Bản đồ 6 file quan trọng nhất trong `src/`

| File | Vai trò ngắn gọn | Điều cần nhớ khi hội đồng hỏi |
| --- | --- | --- |
| `src/main.rs` | Lễ tân HTTP (Axum) | Parse JSON (`ChatRequest`, giới hạn 128 KB), kiểm tên model, mở luồng SSE, endpoint `/v1/chat/completions`, `/experts`, `/api/cache/reset`. |
| `src/engine.rs` | Người điều phối (Tokio) | **Semaphore (1 giấy phép)** → request chen ngang trả `429`; `spawn_blocking` để tính nặng không làm đơ async runtime; channel giới hạn 8 phần tử (backpressure); hủy hợp tác khi client bấm Stop; **nhả permit trước khi gửi sự kiện cuối** để tránh lỗi race 429. |
| `src/olmoe.rs` | Bộ não suy luận (`OlmoeModel`) | Chứa toàn bộ vòng lặp `load_with_gpu_mode`, `generate_inner`, `prefill`, `step_inner`, cache RAM theo lớp (`admit_expert_l2`), KV session (`take_prefix_kv`), `rayon::join` chồng lấn I/O và tính toán. |
| `src/gpu.rs` & `src/gpu_expert.rs` | Tầng GPU & CUDA FFI | Nạp động `libcuda.so`, `libcublas.so`, `libnvrtc.so` bằng `dlopen` (không có GPU vẫn chạy CPU bình thường); cấp phát VRAM; cuBLAS cho dense; biên dịch & chạy kernel INT8 SwiGLU tại chỗ trên GPU; **circuit breaker** (GPU lỗi thì tự rơi về CPU). |
| `src/ram.rs` | Bảo vệ RAM hợp tác | Ước lượng RAM trước khi nạp (vượt ngưỡng thì từ chối ngay lúc khởi động); kiểm tra RSS định kỳ khi chạy để dọn cache hoặc từ chối trước khi kernel OOM kill. |
| `src/safetensors.rs` | Đọc file checkpoint | Quét header các shard `.safetensors` lúc khởi động để lập bảng tra `(tên tensor → shard, offset, độ dài)`; đọc expert theo offset bằng `pread` không làm di chuyển con trỏ file dùng chung. |

### 3.2. Sơ đồ luồng chạy từ lúc bật server đến khi chữ hiện ra

```
[1. Khởi động] tools/demo.sh → main.rs → OlmoeModel::load_with_gpu_mode
   ├─ Đọc config.json (nhận diện OLMoE hay Qwen3)
   ├─ Quét header safetensors (CHƯA nạp expert vào RAM)
   ├─ RAM guard ước lượng bộ nhớ (vượt trần → dừng báo lỗi rõ ràng)
   ├─ Nạp phần dense (FP32 hoặc BF16; embedding có thể để trên đĩa với Qwen3)
   ├─ Nếu bật GPU:
   │    • Chế độ thường (OLMoE): nạp dense lên VRAM + cấp pool expert + biên dịch NVRTC
   │    • Chế độ pool-only (Qwen3, MOE_GPU_DENSE=off): giữ dense trên CPU,
   │      dành toàn bộ VRAM cho pool expert + nạp sẵn theo file MOE_GPU_EXPERT_PLACEMENT
   └─ Khởi tạo cache RAM rỗng (mặc định 64 MiB/lớp)

[2. Người dùng gửi "Where is Mars?"]
   Trình duyệt ──(HTTP POST)──► main.rs (kiểm JSON, tên model)
                                    │
                                    ▼
                               engine.rs (lấy Semaphore; tạo mpsc(8) + oneshot ready)
                                    │ spawn_blocking
                                    ▼
                               olmoe.rs :: generate_inner
                                 ├─ Kiểm RAM guard, tokenize, kiểm context ≤ 512
                                 ├─ Gửi ready() → HTTP trả 200 OK (mở SSE stream)
                                 ├─ take_prefix_kv: tái sử dụng KV nếu trùng đầu hội thoại cũ
                                 ├─ prefill(token mới): layer-major, gom token theo expert  [TTFT]
                                 └─ Lặp decode (step_inner) cho tới EOS hoặc 64 token:
                                      Với mỗi lớp l = 0 .. L-1:
                                        1. RMSNorm → Q, K, V → QK-Norm → RoPE → nối KV
                                        2. Causal Attention (online softmax, GQA) → W_O → + residual
                                        3. RMSNorm → Router → Top-8 expert
                                        4. Phân loại 8 expert:
                                             • Ở VRAM pool (A1 bật) → tính trên GPU
                                             • Ở RAM cache (Hit)    → tính trên CPU
                                             • Thiếu (Miss)         → đọc từ SSD (sắp xếp theo ID)
                                           Dùng rayon::join chạy SONG SONG:
                                             [Đọc các expert Miss từ SSD] || [Tính các expert Hit trên CPU]
                                        5. Tính các expert vừa đọc + đưa vào RAM cache (admit_expert_l2)
                                        6. Cộng kết quả 8 expert theo thứ tự cố định → + residual
                                      Sau lớp cuối: RMSNorm → LM Head → argmax → gửi token qua SSE
                                      Kiểm tra check() (client đã bấm Stop chưa? quá timeout chưa?)
```

### 3.3. Các cơ chế xử lý sự cố (để trả lời câu hỏi về độ ổn định)
- **Người dùng bấm Stop:** Channel phía HTTP đóng → `check()` thấy `tx.is_closed()` → dừng ngay giữa lớp/expert, nhả khóa và giấy phép Semaphore.
- **2 request đến cùng lúc:** Request 2 gọi `try_acquire_owned()` thất bại → trả ngay `429 Too Many Requests` thay vì xếp hàng gây hết RAM hoặc treo timeout.
- **Không có card NVIDIA hoặc driver lỗi:** `dlopen` thất bại lúc khởi động hoặc gặp lỗi CUDA lúc chạy → bật **circuit breaker**, tự động chuyển sang CPU mượt mà.
- **`POST /api/cache/reset`:** Xóa cache RAM, session KV và bộ đệm tái sử dụng để đo Cold Start; **nhưng giữ nguyên các expert đã nạp sẵn theo `MOE_GPU_EXPERT_PLACEMENT`** trên VRAM.

---

## 4. Các quyết định thiết kế & Tại sao lại làm như vậy

Đây là phần hội đồng thích hỏi nhất (*"Tại sao em làm cách A mà không làm cách B?"*).

### 4.1. Tại sao dùng 3 chế độ GPU khác nhau?
1. **CPU-only:** Không có GPU hoặc làm mốc đối chứng (baseline).
2. **Dense + Pool trên VRAM (OLMoE):** Dense FP32 của OLMoE chỉ ~1,4 GB, gọn trong GTX 1650 (4 GB) và RTX 5060 (8 GB). Đưa dense lên GPU giúp attention nhanh hơn **9,4–17,3 lần**, TTFT nhanh hơn **1,24–1,62 lần**; phần VRAM dư chứa được 299 expert (i5) hoặc 960 expert (i7) và tính thẳng trên GPU.
3. **Dense trên CPU + Pool-only trên VRAM (`MOE_GPU_DENSE=off`, Qwen3):** Dense FP32 của Qwen3 nặng ~4,9 GB, không vừa GPU 4 GB. Hơn nữa, theo định luật Amdahl (mục 5.3), dense của Qwen3 chỉ chiếm 12–23% thời gian (tăng tốc vô hạn cũng chỉ nhanh thêm tối đa 1,13–1,30×), còn đọc expert từ SSD chiếm **58–76%**. Do đó giữ dense BF16 trên RAM/CPU và nhường **100% VRAM** cho các expert nóng nhất mang lại hiệu quả lớn hơn hẳn (ngay cả trên i7 8 GB, lượt khám phá P3 cho thấy 1 594 expert không dense GPU đạt 3,74 tok/s, cao hơn 2,44 tok/s của dense GPU + 565 expert).

### 4.2. Chính sách Cache RAM: Tại sao KHÔNG phải LRU thuần?
Trong `src/olmoe.rs`, mỗi lớp có một cache RAM giới hạn byte (mặc định 64 MiB/lớp):
- **Cơ chế thật:** Biến thể **SLRU (2 phân vùng) + LFU có suy giảm (Heat với Aging)**:
  - Mỗi expert có biến đếm `heat` (tăng khi được router chọn; **giảm một nửa sau mỗi 65 536 lượt** để thích nghi khi chủ đề hội thoại đổi).
  - Cache chia 2 vùng: **Thử thách (Probationary — 30%)** chứa expert mới nạp, và **Bảo vệ (Protected — tối đa 70%)** chứa expert đã được dùng lại ít nhất một lần khi đang nằm trong cache.
  - Khi đầy: ưu tiên đuổi expert có **`heat` thấp nhất trong vùng Thử thách** (hòa thì đuổi cái dùng lâu nhất).
- **Tại sao không dùng LRU thuần?** Nếu một đoạn văn lạ gọi liên tục nhiều expert "hiếm" chỉ dùng 1 lần, LRU thuần sẽ đẩy sạch các expert "đa năng" (generalist) hay dùng ra khỏi cache (**cache thrashing**). Tách vùng Bảo vệ 70% giúp giữ lại expert đa năng.
- **Tại sao bỏ bộ lọc Admission?** Nhóm từng thử chỉ nạp vào cache khi `heat` đủ cao, nhưng thực nghiệm cho thấy số lần nạp tăng 1,53% và dữ liệu đọc tăng 2,56% → **gỡ bỏ**.

### 4.3. Chính sách `victim` vs `inclusive` và đặt expert trên VRAM
- **Inclusive:** Expert có thể nằm đồng thời ở cả RAM và VRAM.
- **Victim:** Khi expert bị đuổi khỏi RAM thì mới đẩy lên VRAM (không lưu trùng). Ở giai đoạn đầu (expert tính trên CPU), `victim` giảm tổng thời gian 13–21% so với `inclusive` vì mở rộng tổng số expert khác nhau được giữ. Tuy nhiên, khi expert vẫn tính trên CPU, **cả hai đều chậm hơn tắt tầng VRAM** do chép qua PCIe 33–41 GiB/request.
- **Khi bật tính expert trên GPU (`A1`):** Pool VRAM chuyển sang giữ cố định (không đuổi/chép ngược về RAM → 0 byte VRAM→RAM). Nhưng nếu lấp đầy theo kiểu *"gặp ai trước giữ người đó"* (`fill-only`), mô phỏng chỉ giảm được 17–19% lượt đọc SSD cho Qwen3. Vì vậy nhóm bổ sung **nạp sẵn theo hồ sơ tần suất (`MOE_GPU_EXPERT_PLACEMENT`)** học từ một workload khác → giảm được 28% lượt đọc SSD trên i5 (713 slot) và 62% trên i7 (1 594 slot).

### 4.4. Các tối ưu kỹ thuật cốt lõi trong vòng lặp suy luận
- **Chồng lấn I/O và tính toán (`rayon::join`):** Nếu bước hiện tại có 5 hit và 3 miss, CPU tính 5 hit song song với lúc đọc 3 miss từ SSD → thời gian gần bằng $\max(T_{\text{I/O}}, T_{\text{compute}})$ thay vì $T_{\text{I/O}} + T_{\text{compute}}$.
- **Sắp xếp miss theo ID tăng dần (`sorted_miss_ids.sort_unstable()`):** Đọc tuần tự hơn trên tệp safetensors.
- **Tái sử dụng bộ đệm (`recycled_buffers`):** Mỗi expert 4,5–6 MiB không `malloc`/`free` lại mỗi bước (tránh tốn hàng triệu minor page faults và mảnh vỡ bộ nhớ).
- **Prefill layer-major + gom token theo expert:** Xử lý tất cả token của prompt qua hết lớp 1 rồi mới sang lớp 2; trong mỗi lớp, gom mọi token cùng chọn expert $e$ lại để chỉ nạp expert $e$ **đúng 1 lần**.
- **Tái sử dụng KV theo tiền tố chung dài nhất (LCP — `take_prefix_kv`):** Khi chat nhiều lượt cùng `session_id`, phần prompt cũ trùng khớp được giữ nguyên KV cache, chỉ prefill phần câu hỏi mới (giảm 67,56% thời gian prefill trong khảo sát 104/116 token trùng).
- **Tại sao chỉ dùng 4 luồng CPU (kể cả trên i7 có 24 luồng)?** Vì nhân ma trận INT8 với 1 vector là **memory-bandwidth bound**. Thêm luồng (6/8/12/16/24) chỉ tăng chi phí đồng bộ Rayon mà băng thông RAM đã bão hòa, thậm chí làm tốc độ giảm nhẹ (i7: 7,72 → 7,02 tok/s ở 24 luồng).

### 4.5. Bộ nhớ OS, RAM guard, cgroup v2 và Nghịch lý cache 96 MiB
Cần phân biệt rõ 3 loại bộ nhớ trong Linux:
1. **Anonymous memory (`anon`):** RAM riêng của tiến trình (dense weights, cache expert, KV cache, buffer). Không thể tự giải phóng trừ khi tiến trình tự xóa.
2. **Page cache (`file`):** RAM nhàn rỗi mà kernel Linux tự động dùng để đệm lại các tệp vừa đọc từ SSD. Khi thiếu RAM, kernel **tự động thu hồi** page cache mà không giết tiến trình.
3. **Swap:** Đẩy bộ nhớ ẩn danh ra ổ đĩa — cực chậm và làm méo số đo hiệu năng.

- **RAM guard vs cgroup v2:** RAM guard trong `src/ram.rs` là **bảo vệ hợp tác** (ước lượng trước khi nạp và kiểm tra RSS định kỳ để từ chối sớm với lỗi rõ ràng, ví dụ chặn cấu hình cache 256 MiB/lớp cần 7,29 GB trên ngưỡng 5,37 GB). Nhưng giữa 2 lần kiểm tra, RAM vẫn có thể nhích lên. Do đó trong thực nghiệm, **cgroup v2** (`memory.max`, cấm swap) đóng vai trò **giới hạn cứng ở mức kernel** (tính tổng cả `anon + file`), còn RAM guard đặt thấp hơn trần cgroup 1 GiB.
- **Nghịch lý: Tại sao tăng cache RAM cho Qwen3 từ 64 lên 96 MiB/lớp lại KHÔNG nhanh hơn?**
  - Dưới cùng trần cgroup 10 240 MiB: `Tổng trần = Anon (gồm cache expert) + Page cache`.
  - Tăng cache từ 64 → 96 MiB/lớp (× 48 lớp = +1,5 GiB anon) làm hit rate tăng từ 50% → 60% và lượng byte đọc giảm 20%.
  - **Nhưng** page cache bị bớt đi đúng 1,5 GiB → các lần miss còn lại rơi thẳng xuống SSD thật nhiều hơn, tốc độ đọc chậm đi. Hai hiệu ứng triệt tiêu nhau (tỉ số thời gian 0,787–1,045: không nhất quán).
  - *Kết luận sâu sắc:* Muốn tăng tốc Qwen3 khi bị siết trần RAM, phải bổ sung bộ nhớ **nằm ngoài trần RAM** — đó chính là **VRAM**.

---

## 5. Phương pháp kiểm chứng tính đúng & đo lường khoa học

### 5.1. Kiểm tra tính đúng trên mô hình 30B khi máy chỉ có 16 GB RAM
Máy 16 GB RAM không thể chạy bình thường `AutoModelForCausalLM` của Transformers cho Qwen3-30B (cần >60 GB RAM ở BF16). Nhóm giải quyết bằng **bộ tham chiếu chạy từng lớp** (`tools/stream_reference.py`):
1. Dựng từng lớp $l$ của Transformers, nạp riêng trọng số lớp $l$, chạy forward, rồi giải phóng ngay → RAM đỉnh chỉ **~2,8 GB**.
2. Kiểm chứng công cụ chạy từng lớp này trước trên mô hình nhỏ: khớp với chạy cả mô hình đến sai số $10^{-5}$.
3. Tách riêng **3 bộ logits** để phân biệt *lỗi code engine* với *sai số lượng tử hóa*:
   - `Engine INT8` vs `Transformers INT8` → kiểm **tính đúng của code engine**.
   - `Engine INT8` vs `Transformers BF16 gốc` → đo **mất mát do lượng tử hóa INT8**.

### 5.2. Thiết kế thực nghiệm ABBA và Quy tắc kết luận
- **Tại sao dùng thứ tự A – B – B – A (4 tiến trình mới)?** Nếu đo hết A rồi mới đo B, máy nóng dần lên hoặc page cache thay đổi theo thời gian (độ trôi tuyến tính) sẽ bị tính nhầm thành lợi ích của B. Thứ tự đối xứng ABBA có cùng "thời điểm trung bình" cho cả A và B nên triệt tiêu độ trôi tuyến tính.
- **Quy tắc kết luận chốt trước khi đo (pre-registered protocol):**
  - Mỗi khối chạy 4 prompt hội thoại (vòng 1 warmup bỏ qua, vòng 2 đo → 4 request; với Qwen3 đo 8 request).
  - Ghép cặp (khối 1 với 2, khối 4 với 3) → **8 so sánh** (hoặc **16 so sánh** ở Qwen3).
  - Tính tỉ số $r = t_B / t_A$. Chỉ kết luận B nhanh hơn khi **cả 8/8 (hoặc 16/16) tỉ số đều $< 1/1{,}05$** (nhanh hơn ít nhất 5% ở *mọi* cặp).
  - **Ý nghĩa thống kê (kiểm định dấu — sign test):** Nếu A và B thực sự như nhau, xác suất tất cả các cặp cùng nghiêng về một phía do ngẫu nhiên chỉ là:
    - Với 8 cặp: $2 \times (1/2)^8 = \frac{1}{128} \approx \mathbf{0{,}78\%}$.
    - Với 16 cặp: $2 \times (1/2)^{16} \approx \mathbf{0{,}003\%}$.
- **Kiểm soát nhiễu & tính tái lập:**
  - `preflight_memory.py` kiểm RAM trống, không có swap mới, máy **cắm sạc AC**, GPU không bị giảm xung.
  - Watchdog lấy mẫu mỗi 250 ms, tự dừng nếu engine bị đẩy ra swap.
  - Xóa page cache của checkpoint về 0 byte trước mỗi khối khi đo dưới trần RAM.
  - Mọi hồ sơ lưu mã băm commit, binary, checkpoint, và khóa bằng `CHECKSUMS.sha256`. Các lượt hỏng (ví dụ 1 lượt i5 bị swap, 1 lượt chạy pin tụt xung GPU) **vẫn giữ nguyên trong hồ sơ** để minh bạch.

### 5.3. Định luật Amdahl & Mô phỏng trước khi sửa code
- **Định luật Amdahl:** Nếu một phần việc chiếm tỉ lệ $f$ tổng thời gian được tăng tốc $k$ lần (tối đa $k \to \infty$), mức tăng tốc toàn hệ thống bị chặn bởi:
  $$S \le \frac{1}{(1 - f) + f/k} \le \frac{1}{1 - f}$$
  - Áp dụng cho Qwen3 CPU trên i5: phần dense (attention + LM head) chỉ chiếm $f = 12\%\text{–}23\%$ tổng thời gian → kể cả GPU tính dense trong 0 giây, toàn request cũng chỉ nhanh hơn tối đa $\frac{1}{1-0{,}12} \approx \mathbf{1{,}13\times}$ đến $\frac{1}{1-0{,}23} \approx \mathbf{1{,}30\times}$.
- **Mô phỏng trước khi cài đặt (`tools/sim_vram_expert_pool.py`):**
  - Vì routing không phụ thuộc trạng thái cache, nhóm ghi lại chuỗi routing thật (`MOE_ROUTE_TRACE`) rồi chạy mô phỏng trước.
  - Kiểm chuẩn: khi pool = 0, mô phỏng khớp **tuyệt đối** số hit/miss/eviction của engine ở 8/8 turn.
  - Đặt ngưỡng dừng trước: phải giảm $\ge 25\%$ lượt đọc SSD mới sửa engine. Kết quả mô phỏng 700 slot: `fill-only` chỉ giảm 17–19% (loại), chia đều theo lớp giảm 18–20% (loại), **chọn theo tần suất học từ prompt khác giảm 31%** (đạt ngưỡng → tiến hành cài đặt).

---

## 6. Tổng hợp toàn bộ kết quả thực nghiệm (i5 & i7)

### 6.1. Cấu hình 2 testbed
| Thành phần | Máy `i5` | Máy `i7` |
| --- | --- | --- |
| CPU | Intel Core i5-10500H | Intel Core i7-14650HX (16 nhân, 24 luồng) |
| RAM | 16 GB (15,4 GiB khả dụng) | 16 GB (15,2 GiB khả dụng) |
| GPU | NVIDIA GTX 1650 Max-Q, **4 GB** | NVIDIA RTX 5060 Laptop, **8 GB** |
| OS & Engine | Linux, cgroup v2, 4 luồng CPU | Linux, cgroup v2, 4 luồng CPU |

> **Nguyên tắc sống còn:** Không so tốc độ tuyệt đối giữa `i5` và `i7` (khác CPU, GPU, SSD). Hai máy dùng chung checkpoint (đã kiểm SHA-256: 478/478 file Qwen3 trùng tuyệt đối) để chứng minh **kết luận lặp lại độc lập trên 2 phần cứng khác nhau** và **văn bản sinh ra giống hệt nhau**.

### 6.2. Bảng 1 — Tính đúng trên checkpoint thật (so với Transformers 4.51.3)
| Chỉ số | Engine vs Transformers (cùng INT8) — Qwen3 / OLMoE | Engine INT8 vs Transformers BF16 gốc — Qwen3 / OLMoE |
| --- | --- | --- |
| **Top-1 trùng** | **159/159 (100%)** / **186/186 (100%)** | 157/159 (98,7%) / 184/186 (98,9%) |
| **Top-5 overlap** | 1,000 / 1,000 | 0,945 / 0,972 |
| **$\max\|\Delta z\|$** | $3{,}0 \cdot 10^{-4}$ / $3{,}5 \cdot 10^{-5}$ | 4,50 / 3,15 |
| **KL trung bình (nat)** | **$1{,}2 \cdot 10^{-11}$** / **$3{,}7 \cdot 10^{-12}$** | 0,0089 / 0,0077 |

### 6.3. Bảng 2 — Chuỗi thí nghiệm OLMoE (7 GB): Nơi tính quan trọng hơn nơi chứa
| Thí nghiệm | Kết quả trên `i5` (4 GB VRAM, 299 slot) | Kết quả trên `i7` (8 GB VRAM, 845–960 slot) | Kết luận rút ra |
| --- | --- | --- | --- |
| **1. Tầng VRAM chỉ chứa, tính CPU** (bật vs tắt) | **Tắt nhanh hơn 8/8** (3,13 → 5,53 tok/s; chép PCIe 33–41 GiB/req) | **Tắt nhanh hơn 8/8** (4,92 → 9,75 tok/s; chép PCIe 33–40 GiB/req) | VRAM làm kho thuần túy chỉ thêm chặng chép PCIe. |
| **2. Tính expert trên GPU** (GPU vs tắt tầng, không trần RAM) | **GPU nhanh hơn 8/8** (8,24 → **10,73 tok/s**; tổng t/g 0,743–0,813×; 0 byte VRAM→RAM) | **GPU nhanh hơn 8/8** (4,64 → **50,67 tok/s**; 93,75% expert ở VRAM)* | Tính tại chỗ trên GPU đảo ngược kết quả từ chậm 8/8 sang nhanh 8/8. |
| **3. Dưới trần RAM 5 120 MiB** (xóa page cache, 0 swap) | **GPU nhanh hơn 8/8** (2,14 → **4,13 tok/s**; tổng t/g **0,389–0,616×**) | **GPU nhanh hơn 8/8** (3,83 → **50,56 tok/s**; tổng t/g 0,068–0,104×) | **RAM càng thiếu, lợi ích tính trên GPU càng lớn.** |
| **4. Dưới trần RAM 8 192 MiB** | Không nhất quán (0,566–1,057× do tiến trình ngoài chiếm RAM khối 1) | **GPU nhanh hơn 8/8** (7,85 → **50,27 tok/s**; tổng t/g 0,137–0,204×) | Ghi nhận trung thực theo đúng quy tắc đã chốt. |

*\*Lưu ý về số 50× trên i7 ở mục 2: Kết luận 8/8 đáng tin, nhưng không trích tỉ số 0,086–0,124 làm mức tăng điển hình vì ở lượt đó phía đối chứng đọc tệp chỉ 3,1–3,8 GB/s (thấp hơn mức 6,1–12,1 GB/s ở các lượt i7 khác).*

### 6.4. Bảng 3 — Chuỗi thí nghiệm Qwen3-30B-A3B (30 GB) dưới trần RAM 8–10 GiB
1. **Chạy CPU dưới trần 10 240 MiB và 8 192 MiB (không GPU):**
   - Hoàn thành **32/32 request** (16 trên i5, 16 trên i7), **0 OOM, 0 swap**, bộ nhớ ẩn danh ổn định **~5,6–5,7 GiB** (~19% kích thước checkpoint).
   - Tốc độ sinh trung vị: **1,13–1,34 tok/s** (i5) và **1,53–1,78 tok/s** (i7); TTFT **9,8–11,0 s**.
   - Mỗi request 64 token phải đọc lại **60–91 GB** dữ liệu expert (2–3 lần cả checkpoint), thời gian chờ đọc expert chiếm **58–76%** tổng thời gian (i5).
2. **ABBA: CPU-only (A) vs Pool expert VRAM đặt theo tần suất, dense trên CPU (B), trần 10 240 MiB:**

| Chỉ số | `i5` — A: CPU | `i5` — B: Pool VRAM | `i7` — A: CPU | `i7` — B: Pool VRAM |
| --- | --- | --- | --- | --- |
| Expert trên VRAM | 0 | **713 (11,6%)** | 0 | **1 594 (25,9%)** |
| VRAM cấp phát | 0 | 3,14 GiB | 0 | 7,03 GiB |
| Kết luận ABBA | — | **B nhanh hơn 16/16** | — | **B nhanh hơn 16/16** |
| Tổng thời gian B/A | — | **0,686–0,869** | — | **0,500–0,604** |
| Tốc độ sinh trung vị | 0,94 tok/s | **1,33 tok/s (~1,42×)** | 1,92 tok/s | **3,74 tok/s (~1,95×)** |
| Tổng thời gian trung vị | 82,2 s | **61,5 s** | 47,1 s | **25,8 s** |
| TTFT trung vị | 11,9 s | **10,9 s** | 9,2 s | **6,2 s** |
| Dữ liệu expert đọc / request | 74,6 GB | **52,1 GB** (miss ×0,724) | 74,6 GB | **25,4 GB** (miss ×0,377) |
| Tính expert trên CPU | 24,3–24,6 s | **14,6–17,5 s** | 13,1 s | **5,1–5,3 s** |
| `VmHWM` sau req cuối | 5,64–5,67 GiB | 6,00–6,01 GiB (+~370 MiB) | 5,62–5,63 GiB | 5,90 GiB (+~280 MiB) |
| Văn bản so với A | — | **Khớp 16/16** | — | **Khớp 16/16** |

*Điểm nhấn giải thích:* Mức tăng nhanh hơn dự đoán ban đầu (~1,2× trong protocol) vì có **2 nguồn lợi ích cùng lúc**: (1) giảm 28–62% lượt đọc SSD và (2) CPU bớt việc tính expert (~24s → 15–18s trên i5). Chi phí chỉ là ~280–370 MiB RAM cho CUDA context + 4,2–7,2 s nạp pool một lần lúc khởi động.

### 6.5. Bảng 4 — Các hướng tối ưu KHÔNG mang lại lợi ích (kết quả âm)
| Hướng thử nghiệm | Kết quả đo được | Quyết định | Lý do bản chất |
| --- | --- | --- | --- |
| Prefetch expert khi prefill (OLMoE, i5) | TTFT bật/tắt: 1,240; 1,172 rồi 0,959; 0,928 (không nhất quán) | **Tắt** | Tranh chấp băng thông đọc tệp khi đoán lệch |
| Tăng luồng CPU 6/8/12 (i5) & 8/16/24 (i7) | Không nhanh hơn 4 luồng (i7 24 luồng giảm 7,72 → 7,02 tok/s) | **Giữ 4 luồng** | GEMV INT8 bị chặn bởi băng thông RAM, không phải số nhân |
| Admission filter theo heat (OLMoE, i5) | Lượt nạp tăng 1,53%, byte đọc tăng 2,56% | **Gỡ bỏ** | Chặn nhầm expert sắp dùng lại ngay trong cùng câu |
| Tăng cache RAM 64 → 96 MiB/lớp (Qwen3, i5) | Hit 50%→60%, đọc giảm 20%, nhưng tổng t/g 0,787–1,045 | **Giữ 64 MiB** | Lấy mất 1,5 GiB của page cache dưới cùng trần cgroup |
| Dispatch song song theo nhóm khi prefill | Chậm hơn 7/9 cặp (+4,55% trung vị) | **Loại bỏ** | Chi phí chia tác vụ vượt lợi ích song song |

---

## 7. Giới hạn, hướng phát triển & Chiến thuật bảo vệ cho nhóm 2 người

### 7.1. Giới hạn cần chủ động thừa nhận trước hội đồng
1. **Tính đúng:** Kiểm trên 6 chuỗi ngắn (345 vị trí) trên CPU; chưa đánh giá perplexity trên tập lớn hay benchmark tác vụ (MMLU, GSM8K...).
2. **Phạm vi workload:** ABBA dùng 1 bộ 4 prompt tiếng Anh ngắn (64 token); hồ sơ tần suất Qwen3 học từ `long-prefill` (2 đoạn văn dài), chưa kiểm trên workload quá khác biệt (ngôn ngữ khác, mã nguồn).
3. **Tốc độ đọc tệp** là số đo ở mức engine (`byte yêu cầu / thời gian đọc của engine`), không phải benchmark độc lập của ổ SSD.
4. **Mức cải thiện giữa các thí nghiệm không cộng dồn** (vì điều kiện đo khác nhau) và **không so tốc độ tuyệt đối giữa i5 và i7**.

### 7.2. Hướng phát triển (nếu có thêm 3 tháng)
1. **Cập nhật hồ sơ đặt expert động theo workload** (hiện nạp tĩnh 1 lần lúc khởi động), đánh giá trước bằng chính bộ mô phỏng `sim_vram_expert_pool.py`.
2. **Đối chứng ABBA cách chia VRAM giữa dense và expert** (hiện mới có 1 lượt khám phá P3 trên i7).
3. **Định tuyến nhận biết cache (cache-aware routing)** khi router gần hòa điểm, kèm đánh giá chất lượng.
4. **Đánh giá chất lượng hệ thống trên benchmark chuẩn & perplexity.**

### 7.3. Những câu TUYỆT ĐỐI KHÔNG NÊN NÓI trước hội đồng
- ❌ *"Qwen3 không dùng được GPU 4 GB"* → **Sai** (từ 24/11 đã chứng minh pool VRAM không dense GPU nhanh hơn CPU 16/16 trên GTX 1650 4 GB).
- ❌ *"Engine không bao giờ bị OOM"* → **Sai** (RAM guard là bảo vệ hợp tác; giới hạn cứng thực sự là cgroup v2).
- ❌ *"Chính sách cache là LRU"* → **Sai** (là SLRU 2 vùng 70%/30% + heat có suy giảm).
- ❌ *"Nhanh hơn llama.cpp X lần"* → **Sai** (chưa đo đối chứng với llama.cpp).
- ❌ *"Máy i7 nhanh hơn máy i5 gấp Y lần"* → **Không so sánh chéo hai máy**.
- ❌ *"Trên i7 tính expert trên GPU nhanh gấp 50 lần"* → Nói rõ kết luận 8/8 đáng tin, nhưng mốc A hôm đó đọc tệp chậm bất thường nên không trích 50× làm mức điển hình.

### 7.4. Cách chia nhau ôn & phối hợp bảo vệ cho nhóm 2 người
Hai bạn có thể ôn chung toàn bộ **Phần 1, 2, 6** để ai cũng trả lời được câu hỏi tổng quan và số liệu, sau đó phân vai trả lời sâu khi hội đồng xoáy vào chi tiết:
- **Thành viên A (phụ trách kiến trúc engine, bộ nhớ & i5):**
  - Trình bày bài toán, kiến trúc Rust (`main.rs`, `engine.rs`, `olmoe.rs`), RAM guard + cgroup v2, nghịch lý cache 96 MiB, mô phỏng `sim_vram_expert_pool.py`, và chuỗi số liệu trên **i5 (GTX 1650 4 GB)**.
  - Chạy demo trực tiếp (`tools/demo.sh olmoe-gpu` hoặc `tools/demo.sh qwen3-gpu`) và giải thích các ô số liệu trên giao diện web.
- **Thành viên B (phụ trách lý thuyết, GPU/CUDA, phương pháp đo & i7):**
  - Trình bày Transformer/MoE (OLMoE vs Qwen3), lượng tử hóa INT8 & lý do bỏ INT4, kiểm parity từng lớp với Transformers, nguyên lý PCIe vs tính tại GPU (kernel INT8 NVRTC), quy trình ABBA / kiểm định dấu / Amdahl, và kết quả tái lập độc lập trên **i7 (RTX 5060 8 GB)**.

### 7.5. Bản đồ tra cứu nhanh sang 14 module chi tiết
Khi đọc sổ tay này thấy chỗ nào muốn hiểu sâu hơn hoặc làm bài tập, mở đúng module tương ứng:
- Muốn xem lại **Rust / SIMD / FFI / Axum / SSE**: [01](01-rust-co-ban.md), [02](02-rust-he-thong.md), [03](03-async-web-streaming.md)
- Muốn xem lại **Toán / Transformer / MoE / INT8**: [04](04-toan-va-so-thuc.md), [05](05-transformer.md), [06](06-mixture-of-experts.md), [07](07-luong-tu-hoa.md)
- Muốn xem lại **OS Memory / Cache / CUDA**: [08](08-bo-nho-he-dieu-hanh.md), [09](09-chinh-sach-cache.md), [10](10-gpu-cuda.md)
- Muốn xem lại **Đo ABBA / Kiểm parity / Đọc code**: [11](11-do-luong-hieu-nang.md), [12](12-kiem-thu-tinh-dung.md), [13](13-doc-hieu-moe-tierengine.md)
- Muốn **luyện hỏi–đáp 25+ câu hội đồng**: [14-thuc-hanh-va-bao-ve.md](14-thuc-hanh-va-bao-ve.md) (Phần B)
