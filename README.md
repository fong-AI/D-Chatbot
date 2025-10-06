# 📚 DENTALGPT - HỆ THỐNG CHATBOT NHA KHOA THÔNG MINH

## 🎯 TỔNG QUAN DỰ ÁN

**DentalGPT** là một hệ thống chatbot chuyên về nha khoa được phát triển với kiến trúc microservices hiện đại. Dự án tích hợp nhiều công nghệ AI tiên tiến để cung cấp hỗ trợ chuyên môn về nha khoa thông qua giao diện chat thân thiện và chuyên nghiệp.

### 🏗️ KIẾN TRÚC TỔNG THỂ

```
DentalGPT/
├── 🧠 Training Pipeline (Trainer/)
├── 🚀 Deployment System (Deploy/)
├── 📊 Dataset Processing (Build dataset Dental/)
├── 🔍 RAG System (RAG/, rag_search/)
├── 📈 Evaluation Tools (Dataset/)
└── 🌐 Web Interface (Website/)
```

---

## 🔄 PIPELINE DỰ ÁN

### **Giai đoạn 1: Data Collection & Processing**
```
Raw Data Sources → Data Crawling → Data Processing → Vector Database
```

### **Giai đoạn 2: Model Training**
```
Dataset → Data Augmentation → Fine-tuning → Model Evaluation
```

### **Giai đoạn 3: System Deployment**
```
Model Loading → API Server → Web Interface → User Interaction
```

### **Giai đoạn 4: RAG Integration**
```
User Query → Keyword Extraction → Document Retrieval → Response Generation
```

---

## 📁 CHI TIẾT TỪNG MODULE

## 1. 🧠 TRAINING PIPELINE (`Trainer/`)

### **1.1 Model Architecture (`load_model.py`)**

**Chức năng**: Khởi tạo và cấu hình model base cho training

**Thành phần chính**:
```python
# Base Model Configuration
MODEL_NAME = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
MAX_SEQ = 1024
LOAD_4BIT = True  # Quantization để tiết kiệm memory

# LoRA Configuration
r = 64                    # Rank của LoRA
lora_alpha = 128         # Scaling factor
lora_dropout = 0.0       # Dropout rate
target_modules = [        # Các layer được fine-tune
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj"
]
```

**Hoạt động**:
1. Load pre-trained model từ HuggingFace
2. Cấu hình LoRA adapter cho parameter-efficient fine-tuning
3. Thiết lập quantization 4-bit để giảm memory usage
4. Tính toán số parameters trainable vs total

### **1.2 Dataset Loading (`load_dataset.py`)**

**Chức năng**: Xử lý và format dataset cho training

**Pipeline xử lý**:
```python
# 1. Load dataset từ HuggingFace Hub
train_ds = load_dataset("NV9523/DentalGPT_SFT", split="train")
eval_ds = load_dataset("NV9523/DentalGPT_SFT", split="validation")

# 2. Rename columns theo chuẩn
columns_mapping = {
    "Instruction": "instruction",
    "Câu hỏi": "question", 
    "CoT_Goal": "goal",
    "CoT_Reasoning": "reasoning",
    "CoT_Justification": "justification",
    "Câu trả lời": "answer"
}

# 3. Filter valid data
def is_valid(x):
    return all(x.get(k) for k in required_fields)

# 4. Create training prompts
def create_prompt(batch):
    # Format theo template Chain-of-Thought
    return formatted_prompt
```

**Template format**:
```
<｜begin▁of▁sentence｜>
<｜system｜>
### Hướng dẫn: {instruction}
<｜user｜>
### Câu hỏi: {question}
<｜think｜>
Hãy cùng diễn giải từng bước nào!🤔
<reasoning_cot>
# 🧠 Suy luận của DentalGPT
## 1️⃣ Mục tiêu 📌
{goal}
## 2️⃣ Bước suy nghĩ ⚙️
{reasoning}
## 3️⃣ Giải thích 📝
{justification}
</reasoning_cot>
<｜expert｜>
<experting>
# 👨‍🔬 Chuyên gia
## Trình bày dạng: {format}
## Nội dung về: {content}
## Chuyên sâu về: {specialized}
</experting>
<｜assistant｜>
<answer>
# 💬 Câu trả lời
{answer}
</answer>
<｜end▁of▁sentence｜>
```

### **1.3 Training Configuration (`sft_trainer.py`)**

**Chức năng**: Cấu hình và thực hiện quá trình fine-tuning

**Training Parameters**:
```python
TrainingArguments(
    output_dir="DentalGPT_SFT",
    per_device_train_batch_size=16,      # 4*4 per device
    gradient_accumulation_steps=8,       # 2*4 accumulation
    warmup_steps=250,
    learning_rate=2e-4,
    fp16=not is_bfloat16_supported(),    # Mixed precision
    bf16=is_bfloat16_supported(),
    logging_steps=25,
    save_steps=50,
    save_total_limit=1,
    optim="adamw_8bit",                  # 8-bit optimizer
    weight_decay=0.01,
    lr_scheduler_type="linear",
    dataloader_num_workers=12
)
```

**LoRA Configuration**:
- **Rank**: 64 (số chiều của low-rank matrix)
- **Alpha**: 128 (scaling factor)
- **Target Modules**: Tất cả attention và MLP layers
- **Dropout**: 0.0 (không sử dụng dropout)

**Callback System**:
```python
class CheckpointPush(TrainerCallback):
    def on_save(self, args, state, control, **kwargs):
        # Auto-upload checkpoints lên HuggingFace Hub
        if state.global_step % self.save_steps == 0:
            upload_folder(checkpoint_path, repo_id, token)
```

---

## 2. 🚀 DEPLOYMENT SYSTEM (`Deploy/`)

### **2.1 Main API Server (`main.py`)**

**Chức năng**: FastAPI gateway xử lý requests và routing

**API Endpoints**:

#### **POST `/DentalGPT/chatbot/`**
```python
# Request Parameters
{
    "prompt": str,                    # Câu hỏi của user
    "file_paths": List[str],          # Files đã upload
    "mode": str,                      # "normal", "reason", "deep_reason", "agentic"
    "module": str,                    # "search_all", "search_local", None
    "max_new_tokens": int,            # Số tokens tối đa
    "temperature": float,             # Độ ngẫu nhiên (0.1)
    "top_p": float,                   # Nucleus sampling (0.9)
    "top_k": int,                     # Top-k sampling (50)
    "repetition_penalty": float,      # Penalty cho lặp lại (1.0)
    "do_sample": bool                 # Có sampling hay không
}
```

**Response Types**:
- **Streaming**: `text/markdown` cho normal/reason/deep_reason modes
- **JSON**: `{"response": str}` cho agentic mode

#### **POST `/DentalGPT/upload_files/`**
```python
# File Upload Handler
async def upload_files(files: List[UploadFile]):
    # 1. Tạo thư mục temp_uploads
    # 2. Lưu files tạm thời
    # 3. Trả về danh sách file paths
    return {"file_paths": file_paths}
```

**CORS Configuration**:
```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)
```

### **2.2 Handler System**

#### **2.2.1 Normal Handler (`normal_handler.py`)**

**Chức năng**: Xử lý câu trả lời cơ bản với Chain-of-Thought

**Prompt Template**:
```python
def build_prompt(prompt: str) -> str:
    return (
        "<｜begin▁of▁sentence｜>"
        "<｜system｜>\n"
        f"### Hướng dẫn: Bạn là DentalGPT — một trợ lý ảo về y tế.\n"
        "<｜user｜>\n"
        f"### Câu hỏi:\n{prompt.strip()}\n\n"
        "<｜think｜>\n"
        "Hãy cùng diễn giải từng bước nào!🤔\n"
        "<reasoning_cot>\n"
        "# 🧠 Suy luận của DentalGPT\n"
        f"## 1️⃣ Mục tiêu 📌\nTrả lời đơn giản, đúng trọng tâm, ngắn gọn, dễ hiểu, đúng chuyên môn\n"
        f"## 2️⃣ Bước suy nghĩ ⚙️\nBước 1: Xác định trọng tâm câu hỏi\nBước 2: Trích xuất thông tin y khoa liên quan \nBước 3: Diễn giải theo cách đơn giản, dễ tiếp thu\n"
        f"## 3️⃣ Giải thích 📝\nTrình bày nguyên nhân, tác động và hướng xử lý một cách ngắn gọn, dễ hiểu, tránh thuật ngữ phức tạp.\n"
        "</reasoning_cot>\n"
    )
```

**Workflow**:
1. Build prompt với template
2. Gửi request tới LLM server qua ngrok
3. Stream response về client
4. Handle errors và retry logic

#### **2.2.2 Agentic Handler (`agentic_handler.py`)**

**Chức năng**: Tạo báo cáo chuyên nghiệp theo template

**Template System**:
```python
TEMPLATES = {
    "report": {
        "name": "Báo cáo Khám Nha khoa",
        "sections": [
            "Thông tin bệnh nhân",
            "Khám lâm sàng", 
            "Chẩn đoán",
            "Kế hoạch điều trị",
            "Tiên lượng và hướng dẫn"
        ]
    },
    "thesis": {
        "name": "Luận văn/Đồ án Nha khoa",
        "sections": [
            "Đặt vấn đề",
            "Tổng quan tài liệu",
            "Đối tượng và phương pháp nghiên cứu",
            "Kết quả nghiên cứu",
            "Thảo luận",
            "Kết luận và kiến nghị"
        ]
    },
    "paper": {
        "name": "Bài báo khoa học Nha khoa",
        "sections": [
            "Tóm tắt (Abstract)",
            "Giới thiệu (Introduction)",
            "Vật liệu và phương pháp",
            "Kết quả (Results)",
            "Thảo luận (Discussion)",
            "Kết luận (Conclusion)"
        ]
    }
}
```

**Workflow**:
1. **Detect Template Type**: Phân tích prompt để xác định loại báo cáo
2. **Generate Section Questions**: Sử dụng Gemini tạo câu hỏi hướng dẫn cho từng mục
3. **LLM Content Generation**: Gửi prompt chi tiết tới LLM để sinh nội dung
4. **Content Aggregation**: Thu thập nội dung từ tất cả sections
5. **Final Report Synthesis**: Sử dụng Gemini tổng hợp thành báo cáo cuối cùng

### **2.3 LLM Server (`llmserver/`)**

#### **2.3.1 Model Loader (`model_loader.py`)**

**Chức năng**: Load model đã fine-tune cho inference

```python
def load_model(model_name="NV9523/DentalGPT"):
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=1024,
        dtype=None,
        load_in_4bit=True
    )
    FastLanguageModel.for_inference(model)
    model.eval()
    return model, tokenizer, device
```

#### **2.3.2 Local Server (`local_server.py`)**

**Chức năng**: FastAPI server chạy model inference

**Endpoint**: `POST /model/generate/`

**Parameters**:
```python
{
    "prompt": str,
    "max_new_tokens": int,
    "temperature": float,
    "top_p": float,
    "top_k": int,
    "repetition_penalty": float,
    "do_sample": bool
}
```

**Streaming Implementation**:
```python
async def response_generator():
    while True:
        text = await response_queue.get()
        if text is None:
            break
        yield text
        await asyncio.sleep(0.01)
```

#### **2.3.3 Ngrok Tunnel (`tunnel_ngrok.py`)**

**Chức năng**: Tạo public URL cho local server

```python
def create_tunnel(port: int, auth_token: str):
    ngrok.set_auth_token(auth_token)
    public_url = ngrok.connect(port).public_url
    return public_url
```

### **2.4 Configuration (`config.py`)**

**Chức năng**: Quản lý configuration và URLs

```python
def load_ngrok_url(filepath="config.txt") -> str:
    with open(filepath, "r", encoding="utf-8") as f:
        url = f.readline().strip()
    return url + "/model/generate/"

NGROK_URL = load_ngrok_url()
```

---

## 3. 🔍 RAG SYSTEM (`rag_search/`)

### **3.1 Vector Database RAG (`vectordb_rag.py`)**

**Chức năng**: Retrieval từ local vector database

**Components**:
```python
# 1. Keyword Extraction
kw_model = KeyBERT(model='paraphrase-multilingual-MiniLM-L12-v2')
keywords = kw_model.extract_keywords(query, top_n=5)

# 2. Vector Database
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
db = Chroma(persist_directory="ChromaDB", embedding_function=embedding)

# 3. Document Retrieval
retriever = db.as_retriever(search_kwargs={"k": top_k})
retrieved_docs = retriever.get_relevant_documents(keyword_query)
```

**Workflow**:
1. **Keyword Extraction**: Trích xuất từ khóa từ query bằng KeyBERT
2. **Vector Search**: Tìm kiếm semantic similarity trong ChromaDB
3. **Document Retrieval**: Lấy top-k documents liên quan nhất
4. **Content Return**: Trả về nội dung documents

### **3.2 Internet RAG (`internet_rag.py`)**

**Chức năng**: Live retrieval từ web search

**Components**:
```python
# 1. Keyword Extraction
keywords = extract_keywords_keybert(question, top_n=3)

# 2. Document Chunking
chunked_docs = chunk_documents(documents)
chunked_texts = [doc.page_content for doc in chunked_docs]

# 3. FAISS Index Creation
db = FAISS.from_texts(chunked_texts, embedding)

# 4. Live Retrieval
retriever = db.as_retriever(search_kwargs={"k": top_k_docs})
retrieved_docs = retriever.get_relevant_documents(keyword_query)
```

**Workflow**:
1. **Keyword Extraction**: Tương tự vectordb_rag
2. **Document Processing**: Chunk documents thành segments nhỏ
3. **FAISS Index**: Tạo index tạm thời cho documents
4. **Semantic Search**: Tìm kiếm trong index
5. **Content Return**: Trả về relevant content

### **3.3 Google Search API (`google_search_api.py`)**

**Chức năng**: Tìm kiếm thông tin từ Google

**Configuration**:
```python
API_KEY = os.getenv("GOOGLE_API_KEY")
CSE_ID = os.getenv("GOOGLE_CSE_ID")
```

**Search Process**:
```python
def tool_search(query, api_key=API_KEY, cse_id=CSE_ID, num_results=5):
    service = build("customsearch", "v1", developerKey=api_key)
    res = service.cse().list(q=query, cx=cse_id, num=num_results).execute()
    
    results = []
    for item in res['items']:
        content = get_page_content(item['link'])  # Web scraping
        results.append({
            'title': item['title'],
            'link': item['link'],
            'snippet': item['snippet'],
            'content': content
        })
    return results
```

**Web Scraping**:
```python
def get_page_content(url):
    response = requests.get(url, timeout=10)
    soup = BeautifulSoup(response.text, 'html.parser')
    paragraphs = soup.find_all('p')
    content = "\n".join([p.get_text() for p in paragraphs])
    return content.strip()
```

### **3.4 Content Augmentation (`augmented.py`)**

**Chức năng**: Tăng cường context với Gemini

**Process**:
```python
def augmented(query, context, model_name="models/gemini-1.5-flash-latest"):
    prompt = f"""
    Dựa trên thông tin truy xuất bên dưới, hãy tóm tắt ngắn gọn và đầy đủ 
    các ý chính có liên quan trực tiếp đến câu truy vấn: "{query}".
    
    Yêu cầu:
    - Chỉ giữ lại các chi tiết thực sự cần thiết
    - Ưu tiên thông tin cụ thể, dữ kiện, số liệu
    - Lược bỏ nội dung trùng lặp, không liên quan
    - Tạo ra một ngữ cảnh súc tích, đầy đủ và hữu ích
    
    Thông tin truy xuất: {context}
    """
    
    summary = call_gemini(prompt, model_name=model_name)
    return summary
```

### **3.5 Router Format (`router_format.py`)**

**Chức năng**: Phân tích query để xác định loại file cần tìm

**File Type Detection**:
```python
def detect_file_type(query: str) -> str | None:
    keywords = {
        "pdf": ["pdf", "tài liệu pdf", "tập tin pdf"],
        "docx": ["word", "doc", "docx", "tài liệu word"],
        "jpg": ["jpg", "jpeg", "ảnh", "image", "hình ảnh"],
        "mp4": ["mp4", "video", "clip", "phim"],
        "mp3": ["mp3", "audio", "nhạc", "âm thanh"],
        # ... nhiều loại file khác
    }
    
    for file_type, kw_list in keywords.items():
        for keyword in kw_list:
            if keyword in query.lower():
                return file_type
    return None
```

---

## 4. 📊 DATASET PROCESSING (`Build dataset Dental/`)

### **4.1 Data Augmentation (`Augmentation/aug_dataset.py`)**

**Chức năng**: Tạo dữ liệu paraphrase để tăng kích thước dataset

**Model**: MT5 (Multilingual T5) cho paraphrase generation

**Process**:
```python
def augment_and_save_paraphrases(
    dataset_name: str,
    checkpoint: str = "chieunq/vietnamese-sentence-paraphase",
    num_return_sequences: int = 10
):
    # 1. Load MT5 model
    tokenizer = MT5Tokenizer.from_pretrained(checkpoint)
    model = MT5ForConditionalGeneration.from_pretrained(checkpoint)
    
    # 2. Load dataset
    dataset = load_dataset(dataset_name, split="train")
    
    # 3. Generate paraphrases
    for example in dataset:
        paraphrases = paraphrase(example["Câu hỏi"])
        # Save to Excel file
        save_paraphrases_to_excel(paraphrases, example)
```

**Paraphrase Generation**:
```python
def paraphrase(text, num_return_sequences=10):
    inputs = tokenizer(text, padding='longest', max_length=512, 
                      truncation=True, return_tensors='pt')
    outputs = model.generate(
        inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_length=512,
        num_return_sequences=num_return_sequences,
        do_sample=True,
        top_p=0.95
    )
    return [tokenizer.decode(o, skip_special_tokens=True) for o in outputs]
```

### **4.2 Data Formatting (`Format_data/format.ipynb`)**

**Chức năng**: Gộp và chuẩn hóa dữ liệu từ nhiều files

**Process**:
```python
# 1. Đọc tất cả files trong thư mục
for file in os.listdir(folder_path):
    if file.endswith(('.csv', '.xlsx')):
        df = pd.read_excel(file_path)
        # Lọc các cột cần thiết
        df_filtered = df[required_columns]
        all_dataframes.append(df_filtered)

# 2. Gộp tất cả DataFrames
merged_df = pd.concat(all_dataframes, ignore_index=True)

# 3. Xuất file kết quả
merged_df.to_excel('Dental_CoT_dataset.xlsx', index=False)
```

**Required Columns**:
- `Câu hỏi`: Câu hỏi gốc
- `CoT_Goal`: Mục tiêu suy luận
- `CoT_Reasoning`: Quá trình suy luận
- `CoT_Justification`: Giải thích
- `Câu trả lời`: Câu trả lời cuối cùng

### **4.3 Data Labeling (`Labeling/Labeling.ipynb`)**

**Chức năng**: Phân cụm và gán nhãn cho dữ liệu

**Clustering Process**:
```python
# 1. Encode texts thành vectors
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
embeddings = model.encode(texts)

# 2. KMeans clustering
kmeans = KMeans(n_clusters=5, random_state=42)
cluster_labels = kmeans.fit_predict(embeddings)

# 3. Gán nhãn cluster
df['cluster'] = cluster_labels

# 4. Visualization với UMAP
reducer = umap.UMAP(random_state=42)
embedding_2d = reducer.fit_transform(embeddings)
```

### **4.4 Data Processing (`Process_data/`)**

**Chức năng**: Xử lý và chuẩn bị dữ liệu cuối cùng

**Components**:
- **538 Excel files**: Dữ liệu đã được xử lý
- **API Gemini.txt**: Danh sách API keys cho Gemini
- **Data_processed/**: Thư mục chứa files đã xử lý

---

## 5. 📈 EVALUATION SYSTEM (`Dataset/`)

### **5.1 Model Evaluation (`evaluation.py`)**

**Chức năng**: Đánh giá chất lượng model

**Metrics**:
```python
# 1. Perplexity
def calculate_perplexity(model, tokenizer, texts):
    encodings = tokenizer(texts, return_tensors='pt', padding=True)
    with torch.no_grad():
        outputs = model(encodings.input_ids, labels=encodings.input_ids)
        loss = outputs.loss
    return torch.exp(loss).item()

# 2. BLEU Score
bleu = load("bleu")
bleu_result = bleu.compute(predictions=predictions, references=references)

# 3. ROUGE Score
rouge = load("rouge")
rouge_result = rouge.compute(predictions=predictions, references=references)

# 4. BERTScore
P, R, F1 = bert_score(predictions, references, lang="vi")
```

### **5.2 Dataset Evaluation (`evaluation.py`)**

**Chức năng**: Phân tích chất lượng dataset

**Analysis Components**:
```python
class DentalDatasetEvaluator:
    def __init__(self, dataset_name, sample_size=None):
        self.dataset = load_dataset(dataset_name, split=f"train[:{sample_size}]")
        self.metrics = {
            'bleu': load("bleu"),
            'rouge': load("rouge"),
            'readability': textstat
        }
    
    def _calculate_text_metrics(self, text):
        return {
            'word_count': len(nltk.word_tokenize(text)),
            'char_count': len(text),
            'sentence_count': len(nltk.sent_tokenize(text)),
            'flesch_reading_ease': textstat.flesch_reading_ease(text),
            'lexical_diversity': len(set(words)) / len(words)
        }
    
    def _analyze_content_distribution(self):
        topics = [example['Chủ đề'] for example in self.dataset]
        return dict(Counter(topics))
```

---

## 6. 🌐 WEB INTERFACE (`Website/`)

### **6.1 Main Interface (`templates/index.html`)**

**Chức năng**: Giao diện chat chính

**Features**:
- **Real-time Chat**: Streaming response với typing indicator
- **Multi-mode Support**: 4 chế độ trả lời khác nhau
- **File Upload**: Drag & drop cho PDF và images
- **Python Execution**: Chạy code Python trong browser
- **Markdown Rendering**: Hiển thị formatted text
- **Collapsible Sections**: Reasoning và expert analysis có thể thu gọn

**UI Components**:
```html
<!-- Chat Interface -->
<div id="chat-box" class="bg-white/90 backdrop-blur-sm shadow-2xl rounded-xl">
    <!-- Messages container -->
</div>

<!-- Input Form -->
<div class="flex items-center gap-3">
    <input id="user-input" type="text" placeholder="Nhập câu hỏi về nha khoa...">
    <button onclick="sendMessage('normal')">Gửi</button>
</div>

<!-- Mode Buttons -->
<div class="flex gap-2">
    <button onclick="sendMessage('reason')">🧠 Suy luận</button>
    <button onclick="sendMessage('deep_reason')">🔬 Suy luận sâu</button>
    <button onclick="sendMessage('agentic')">🔬 Agentic</button>
    <button onclick="toggleSearch()">🔎 Search</button>
</div>

<!-- File Upload -->
<input id="file-input" type="file" multiple accept=".pdf,image/*">
```

### **6.2 JavaScript Functionality**

**Chat Management**:
```javascript
class ChatTemplate {
    constructor() {
        this.sections = {
            reasoning_cot: { title: "🧠 Quá trình suy luận", visible: false },
            experting: { title: "👨‍🔬 Phân tích chuyên gia", visible: false },
            answer: { title: "", visible: true }
        };
    }
    
    async render() {
        // Render collapsible sections
        // Render answer section
        // Process Python code blocks
    }
}
```

**Python Execution**:
```javascript
async function autoExecutePythonCode(code) {
    // Initialize Pyodide
    pyodide = await loadPyodide();
    await pyodide.loadPackage("matplotlib");
    
    // Execute code
    await pyodide.runPythonAsync(code);
    
    // Get results (text output, plots, etc.)
    const textOutput = await pyodide.runPythonAsync("sys.stdout.getvalue()");
    const imageOutput = await pyodide.runPythonAsync(plot_generation_code);
    
    return resultHtml;
}
```

**API Communication**:
```javascript
async function sendMessage(mode = "normal") {
    const params = {
        prompt: prompt,
        file_paths: file_paths,
        max_new_tokens: parseInt(document.getElementById("max_tokens").value),
        temperature: parseFloat(document.getElementById("temperature").value),
        mode: mode,
        module: isSearchEnabled ? "search_all" : null
    };
    
    const response = await fetch(apiUrl, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(params)
    });
    
    // Handle streaming response
    const reader = response.body.getReader();
    // Process chunks...
}
```

---

## 7. 🔧 UTILITY MODULES

### **7.1 Gemini Integration (`gemini_tool/`)**

**Chức năng**: Tích hợp Google Gemini API

**API Key Management**:
```python
def get_all_api_keys():
    return [value for key, value in os.environ.items() 
            if key.startswith("GOOGLE_API_KEY_")]

def call_gemini(prompt: str, model_name: str = "models/gemini-1.5-flash-latest"):
    api_keys = get_all_api_keys()
    
    for key in api_keys:
        try:
            genai.configure(api_key=key)
            model = genai.GenerativeModel(model_name=model_name)
            response = model.generate_content(prompt, stream=True)
            
            full_response = ""
            for chunk in response:
                full_response += chunk.text
            return full_response
        except Exception as e:
            continue
```

**File Processing**:
```python
def send_files_and_prompt(prompt, file_paths):
    # Process uploaded files
    # Extract text content
    # Combine with prompt
    # Return enhanced prompt
```

### **7.2 Vector Database Builder (`vectordb/build_vectordb.py`)**

**Chức năng**: Xây dựng vector database từ documents

**Document Processing**:
```python
def load_file(filepath):
    if filepath.endswith(".pdf"):
        loader = PyMuPDFLoader(filepath)
    elif filepath.endswith(".docx"):
        loader = Docx2txtLoader(filepath)
    elif filepath.endswith(".txt"):
        loader = TextLoader(filepath)
    return loader.load()

def chunk_documents(documents, chunk_size=2000, chunk_overlap=200):
    splitter = CharacterTextSplitter(
        chunk_size=chunk_size, 
        chunk_overlap=chunk_overlap
    )
    return splitter.split_documents(documents)

def save_to_vector_db(documents, persist_dir="ChromaDB"):
    embedding = HuggingFaceEmbeddings(
        model_name="paraphrase-multilingual-MiniLM-L12-v2"
    )
    db = Chroma.from_documents(documents, embedding, persist_directory=persist_dir)
    db.persist()
```

---

## 🔄 WORKFLOW TỔNG THỂ

### **1. Training Workflow**
```
Raw Data → Data Processing → Data Augmentation → 
Dataset Creation → Model Fine-tuning → Model Evaluation → 
Model Upload to HuggingFace
```

### **2. Deployment Workflow**
```
Model Loading → LLM Server Start → Ngrok Tunnel → 
API Gateway → Web Interface → User Interaction
```

### **3. Inference Workflow**
```
User Query → API Gateway → Handler Selection → 
RAG Processing (Optional) → LLM Generation → 
Response Streaming → UI Rendering
```

### **4. RAG Workflow**
```
Query → Keyword Extraction → Document Retrieval → 
Content Augmentation → Enhanced Prompt → 
LLM Generation → Response
```

---

## 📊 PERFORMANCE METRICS

### **Model Performance**
- **Trainable Parameters**: ~64M (LoRA)
- **Total Parameters**: 8B (Base model)
- **Memory Usage**: ~4GB (4-bit quantization)
- **Inference Speed**: ~50-100 tokens/second

### **System Performance**
- **Response Time**: 2-5 seconds (normal mode)
- **Streaming Latency**: <100ms per chunk
- **Concurrent Users**: 10-20 (depending on hardware)
- **File Upload**: Supports up to 10MB files

### **Dataset Statistics**
- **Total Samples**: 538 Excel files processed
- **Augmented Samples**: 10x original size
- **Vector Database**: 29,343 documents indexed
- **Languages**: Vietnamese (primary), English (secondary)

---

## 🚀 DEPLOYMENT GUIDE

### **1. Prerequisites**
```bash
# Python dependencies
pip install -r requirements.txt

# HuggingFace token
export HUGGINGFACE_TOKEN="your_token"

# Google API keys
export GOOGLE_API_KEY_1="your_key_1"
export GOOGLE_API_KEY_2="your_key_2"
# ... more keys for redundancy

# Ngrok token
export NGROK_AUTH_TOKEN="your_ngrok_token"
```

### **2. Training Setup**
```bash
# 1. Prepare dataset
cd "Build dataset Dental/Process_data"
python format_data.py

# 2. Start training
cd ../../Trainer
python train.py --hf_token $HUGGINGFACE_TOKEN --wandb_key $WANDB_KEY
```

### **3. Deployment Setup**
```bash
# 1. Start LLM server
cd Deploy/llmserver
python local_server.py

# 2. Start main API
cd ..
python main.py

# 3. Access web interface
# Open http://localhost:8000
```

### **4. RAG Setup**
```bash
# 1. Build vector database
cd vectordb
python build_vectordb.py

# 2. Configure search APIs
# Set GOOGLE_API_KEY and GOOGLE_CSE_ID in .env
```

---

## 🔒 SECURITY CONSIDERATIONS

### **Current Security Issues**
- API keys hardcoded in source code
- No authentication/authorization
- CORS allows all origins
- No rate limiting

### **Recommended Security Measures**
1. **Environment Variables**: Move all secrets to .env files
2. **API Authentication**: Implement JWT or OAuth2
3. **CORS Configuration**: Restrict to specific domains
4. **Rate Limiting**: Implement request throttling
5. **Input Validation**: Sanitize all user inputs
6. **HTTPS**: Use SSL/TLS for production

---

## 📈 SCALING RECOMMENDATIONS

### **Short-term Scaling**
1. **Caching**: Implement Redis for response caching
2. **Load Balancing**: Use nginx for multiple instances
3. **Database Optimization**: Index vector database properly
4. **CDN**: Use CloudFlare for static assets

### **Long-term Scaling**
1. **Microservices**: Split into separate services
2. **Container Orchestration**: Use Kubernetes
3. **Auto-scaling**: Implement horizontal scaling
4. **Monitoring**: Add comprehensive observability

---

## 🎯 CONCLUSION

DentalGPT là một dự án **có tiềm năng cao** với kiến trúc hiện đại và tính năng phong phú. Dự án thể hiện sự hiểu biết sâu sắc về:

- **AI/ML Engineering**: Fine-tuning, RAG, multi-modal processing
- **Software Architecture**: Microservices, API design, frontend integration  
- **Domain Knowledge**: Chuyên môn nha khoa được tích hợp tốt

Với một số cải tiến về security, performance và testing, dự án có thể trở thành một sản phẩm production-ready chất lượng cao phục vụ cộng đồng nha khoa Việt Nam.

**Key Strengths**:
- ✅ Kiến trúc modular và scalable
- ✅ Chain-of-Thought reasoning
- ✅ Multi-modal capabilities
- ✅ Real-time streaming
- ✅ Professional templates

**Areas for Improvement**:
- ⚠️ Security hardening
- ⚠️ Performance optimization
- ⚠️ Comprehensive testing
- ⚠️ Monitoring and logging

Dự án này là một ví dụ xuất sắc về việc áp dụng AI vào lĩnh vực y tế chuyên môn! 🚀
