# Multimodal Vision Analysis (Images, Charts & Diagrams)

## Groq Vision API Limits & Specifications (Step 1)

| Parameter | Specification | Details / Reference |
| :--- | :--- | :--- |
| **Active Production Model** | `qwen/qwen3.8-27b` | Official production multimodal vision model on Groq Cloud LPU |
| **Preview Vision Models** | `llama-3.2-11b-vision-preview`, `llama-3.2-90b-vision-preview` | Deprecated / preview tier |
| **Max Image Payload Size** | **20 MB** per request | Base64 data URI (`data:image/jpeg;base64,...`) and external URL |
| **Max Images Per Request** | **3 images** per request | Groq Chat Completions endpoint limit |
| **Input Tokens Per Image** | **2,048 tokens** | Fixed tile token allocation per processed image |
| **Context Window** | **131,072 tokens** | Max prompt + completion token context |
| **Structured Output** | JSON Mode (`response_format={"type": "json_object"}`) | Pydantic validation with schema enforcement |

### Exact Groq Vision Message Format
```python
{
    "role": "user",
    "content": [
        {
            "type": "text",
            "text": "You describe images from business and academic documents so the description can be searched later..."
        },
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{base64_encoded_image_bytes}"
            }
        }
    ]
}
```

---

## Architecture & How It Works

```mermaid
flowchart TD
    A[Document Upload: PDF / DOCX / PPTX / PNG / JPG] --> B{MULTIMODAL_ENABLED & analyze_images?}
    B -- No --> C[Standard Narrative / Tabular Ingestion]
    B -- Yes --> D{PII_MASKING in cloud, always?}
    D -- Yes --> E[Log Warning & Skip Vision<br/>Protect sensitive data]
    D -- No --> F[Multimodal Extractor]
    
    F --> F1[PyMuPDF Embedded Images & Vector Renderings]
    F --> F2[DOCX word/media/ ZIP Extraction]
    F --> F3[PPTX Picture Shapes & Slide Tracking]
    F --> F4[Standalone PNG / JPEG Images]
    
    F1 & F2 & F3 & F4 --> G[Filter & Normalize]
    G --> G1[Skip icons: width < 120px or area < 40,000px]
    G --> G2[Deduplicate by SHA-256 within Document]
    G --> G3[Resize longest side <= 1568px & Convert to RGB JPEG]
    G --> G4[Cap at VISION_MAX_IMAGES_PER_DOC]
    
    G4 --> H{Check vision_cache Table}
    H -- Cache Hit --> I[Load Description from Database]
    H -- Cache Miss --> J[Groq Cloud Vision API<br/>qwen/qwen3.8-27b]
    
    J --> K[Validate JSON Schema via Pydantic]
    K -- Relevant: True --> L[Save to vision_cache & Generate Chunk Text]
    K -- Relevant: False --> M[Ignore Decorative / Stock Images]
    
    L --> N[LangChain Document<br/>type='image_description']
    I --> N
    
    N --> O[Bypass Recursive Splitter]
    C --> P[Recursive Chunking]
    O & P --> Q[Embedding Pipeline & Vector Store Index]
```

---

## Configuration Settings

All multimodal settings are configured via environment variables in `.env` and declared in `src/config.py`:

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `MULTIMODAL_ENABLED` | `false` | Master feature flag. Feature is strictly **OFF** by default. |
| `VISION_MODEL` | `qwen/qwen3.8-27b` | Groq vision model identifier. |
| `VISION_MAX_IMAGES_PER_DOC` | `20` | Max images processed per single document upload (prevents token exhaustion). |
| `VISION_MIN_SIDE_PX` | `120` | Minimum dimension in pixels to skip small icons, bullets, and glyphs. |
| `VISION_MIN_AREA_PX` | `40000` | Minimum bounding area in pixels (e.g. 200x200) to skip decorative logos. |
| `VISION_RENDER_DPI` | `150` | DPI used to render vector-heavy pages (>= 30 drawings) as a chart image. |
| `VISION_MAX_SIDE_PX` | `1568` | Longest edge resize threshold prior to base64 encoding. |
| `VISION_TIMEOUT_SECONDS` | `60` | HTTP request timeout for Groq vision API completions. |
| `VISION_CONCURRENCY` | `2` | Worker pool concurrency for parallel vision queries. |
| `VISION_PROMPT_VERSION` | `"1"` | Version tag incorporated into database cache key. |

---

## Privacy & Security

> [!WARNING]
> **Privacy Notice**: When `MULTIMODAL_ENABLED=true` and `analyze_images=true`, document images, charts, and diagrams are transmitted over HTTPS to Groq Cloud LPU (`api.groq.com`).
> 
> If `PII_MASKING` is configured to `"cloud"` or `"always"`, **image analysis is automatically bypassed and skipped**. Because visual images cannot be reliably masked before transit, the system refuses to send them to the cloud provider, logging an explicit audit warning and informing the user.

---

## Cost Optimization & Caching

1. **In-Document Deduplication**: Slide decks and reports repeating corporate logos or header graphics on every slide are deduplicated via SHA-256 so each distinct image is described only once.
2. **Persistent Database Caching (`vision_cache`)**:
   - Cache key: `SHA256(image_bytes + VISION_MODEL + VISION_PROMPT_VERSION)`.
   - Subsequent uploads of identical documents or images produce **0 external API calls**.
3. **Relevance Filtering**: Images identified by the vision model with `relevant=false` (dividers, stock borders, background gradients) generate **no chunks**, keeping vector search clean and compact.

---

## How to Turn It On

### 1. Backend Configuration
Enable the feature flag in your `.env` file:
```env
MULTIMODAL_ENABLED=true
VISION_MODEL=qwen/qwen3.8-27b
```

### 2. Frontend Sidebar Checkbox
When `MULTIMODAL_ENABLED=true`, the web interface (`/status`) reports `multimodal_enabled: true`.
The document upload sidebar will display a toggle:
- ☑ **Analyze images and charts (slower)**
- Default is enabled, saved in `localStorage`, and allows uploading PDF, DOCX, PPTX, and standalone `.png`, `.jpg`, `.jpeg` images.
- Retrieved sources created from image analysis display a dedicated **🖼️ image** badge in the Source Panel.
