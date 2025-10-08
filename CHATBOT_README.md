# 🤖 Book Chatbot API

API server chuyên dụng cho AI chatbot khuyến nghị sách.

## 🚀 Khởi chạy nhanh

### 1. Activate môi trường ảo
```bash
book_api_env\Scripts\activate
```

### 2. Chạy chatbot server
```bash
python chatbot_server.py
```

### 3. Test chatbot
```bash
python test_chatbot.py
```

## 📚 API Endpoints

### Base URL: `http://localhost:8000`

### 🏠 Root endpoint
```
GET /
```

### 🔍 Health check
```
GET /health
```

### 💬 Simple chat (không cần auth)
```
POST /chat/simple?message=your_message
```

### 🤖 Full chat
```
POST /chat
```
**Body:**
```json
{
  "message": "Can you recommend some books?",
  "conversation_id": "optional-id",
  "user_id": "optional-user-id"
}
```

### 📊 Chat statistics (cần auth)
```
GET /chat/stats
Authorization: Bearer demo-chatbot-key
```

## 🧪 Test Examples

### Test với curl:
```bash
# Health check
curl http://localhost:8000/health

# Simple chat
curl -X POST "http://localhost:8000/chat/simple?message=Hello"

# Full chat
curl -X POST "http://localhost:8000/chat" \
     -H "Content-Type: application/json" \
     -d '{"message": "Recommend me a good book"}'
```

### Test với Python:
```python
import requests

# Simple chat
response = requests.post(
    "http://localhost:8000/chat/simple",
    params={"message": "Hello chatbot!"}
)
print(response.json())

# Full chat
response = requests.post(
    "http://localhost:8000/chat",
    json={
        "message": "I love science fiction. Any recommendations?",
        "conversation_id": "user123"
    }
)
print(response.json())
```

## 🔧 Configuration

### Environment Variables
```bash
PORT=8000
HOST=0.0.0.0
CHATBOT_API_KEY=demo-chatbot-key
```

### Trong .env file:
```
CHATBOT_API_KEY=your-secure-key
GEMINI_API_KEY=your-gemini-key
```

## 📖 API Documentation

Khi server đang chạy:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## 🎯 Tích hợp vào ứng dụng

### JavaScript Example:
```javascript
async function chatWithBot(message) {
    const response = await fetch('http://localhost:8000/chat/simple', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/x-www-form-urlencoded',
        },
        body: `message=${encodeURIComponent(message)}`
    });
    
    const data = await response.json();
    return data.response;
}

// Usage
chatWithBot("Recommend me a romance novel")
    .then(response => console.log(response));
```

### React Component Example:
```jsx
import { useState } from 'react';

function ChatBot() {
    const [message, setMessage] = useState('');
    const [response, setResponse] = useState('');
    const [loading, setLoading] = useState(false);

    const sendMessage = async () => {
        setLoading(true);
        try {
            const res = await fetch('http://localhost:8000/chat/simple', {
                method: 'POST',
                headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
                body: `message=${encodeURIComponent(message)}`
            });
            const data = await res.json();
            setResponse(data.response);
        } catch (error) {
            setResponse('Error: ' + error.message);
        }
        setLoading(false);
    };

    return (
        <div>
            <input 
                value={message} 
                onChange={(e) => setMessage(e.target.value)}
                placeholder="Ask for book recommendations..."
            />
            <button onClick={sendMessage} disabled={loading}>
                {loading ? 'Thinking...' : 'Send'}
            </button>
            {response && <div className="response">{response}</div>}
        </div>
    );
}
```

## 🛠️ Development

### Project Structure:
```
chatbot/
├── chatbot_server.py          # Main chatbot API server
├── enhanced_rag_chatbot.py    # RAG chatbot implementation
├── test_chatbot.py           # Test script
├── book_api_env/             # Virtual environment
└── .env                      # Environment variables
```

### Adding Features:
1. **New chat endpoints**: Add routes in `chatbot_server.py`
2. **Improve chatbot**: Modify `enhanced_rag_chatbot.py`
3. **Add persistence**: Integrate database for chat history

## 🔍 Troubleshooting

### Chatbot không khởi động:
1. Check môi trường ảo được activate
2. Kiểm tra dependencies: `pip list`
3. Check logs khi start server

### Vector database error:
- Không ảnh hưởng chức năng chính
- Chatbot vẫn hoạt động với fallback responses

### Port bị chiếm:
```bash
# Change port
python chatbot_server.py --port 8001
```

## 🚀 Production Deployment

### Docker:
```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
EXPOSE 8000
CMD ["python", "chatbot_server.py"]
```

### Run:
```bash
docker build -t book-chatbot .
docker run -p 8000:8000 book-chatbot
```

---

**🎉 Chatbot API sẵn sàng tích hợp!**