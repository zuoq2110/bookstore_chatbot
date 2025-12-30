#!/usr/bin/env python3
"""
Chatbot API Server
FastAPI-based REST API chuyên dụng cho chatbot RAG
"""

from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import uvicorn
import os
import sys
import logging
from datetime import datetime
import json
from contextlib import asynccontextmanager
import re
from enum import Enum
import google.generativeai as genai

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import chatbot module
try:
    from enhanced_rag_chatbot import EnhancedRAGChatbot
    CHATBOT_AVAILABLE = True
    logger.info("✅ Enhanced RAG chatbot imported successfully")
except ImportError as e:
    logger.warning(f"⚠️ Enhanced RAG chatbot import error: {e}")
    try:
        from simple_chatbot import SimpleChatbot as EnhancedRAGChatbot
        CHATBOT_AVAILABLE = True
        logger.info("✅ Simple chatbot imported as fallback")
    except ImportError:
        EnhancedRAGChatbot = None
        CHATBOT_AVAILABLE = False
        logger.error("❌ No chatbot available")

# Global chatbot instance
chatbot = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan event handler for startup and shutdown"""
    # Startup
    global chatbot
    
    try:
        logger.info("🤖 Initializing chatbot system...")
        
        # Initialize chatbot
        if CHATBOT_AVAILABLE and EnhancedRAGChatbot:
            try:
                chatbot = EnhancedRAGChatbot()
                logger.info("✅ Chatbot initialized successfully")
            except Exception as e:
                logger.warning(f"⚠️ Primary chatbot initialization failed: {e}")
                logger.info("🔄 Trying fallback chatbot...")
                try:
                    from simple_fallback_chatbot import SimpleFallbackChatbot
                    chatbot = SimpleFallbackChatbot()
                    logger.info("✅ Fallback chatbot initialized successfully")
                except Exception as fallback_error:
                    logger.error(f"❌ Fallback chatbot also failed: {fallback_error}")
                    chatbot = None
        else:
            logger.warning("⚠️ No chatbot modules available")
            chatbot = None
        
        logger.info("🚀 Chatbot API startup completed successfully")
        
    except Exception as e:
        logger.error(f"❌ Startup failed: {e}")
        # Don't crash the server, just log the error
    
    yield
    
    # Shutdown
    logger.info("🛑 Chatbot API shutting down...")

# Pydantic models
class ChatRequest(BaseModel):
    """Request model for chatbot interactions"""
    message: str = Field(..., description="User message", min_length=1, max_length=1000)
    conversation_id: Optional[str] = Field(None, description="Conversation ID for context")
    user_id: Optional[str] = Field(None, description="User ID for personalization")

class BookInfo(BaseModel):
    """Book information model"""
    title: str
    author: str
    category: Optional[str] = None
    current_price_vnd: Optional[int] = None
    original_price_vnd: Optional[int] = None
    rating: Optional[float] = None
    reviews: Optional[int] = None
    pages: Optional[int] = None
    publisher: Optional[str] = None
    quantity: Optional[int] = None
    similarity_score: Optional[float] = None
    image_url: Optional[str] = None
    description: Optional[str] = None
    isbn: Optional[str] = None

class ChatResponse(BaseModel):
    """Response model for chatbot"""
    status: str
    response: str
    conversation_id: Optional[str] = None
    books: Optional[List[BookInfo]] = None
    response_time_ms: Optional[float] = None

class APIResponse(BaseModel):
    """Generic API response model"""
    status: str
    message: str
    data: Optional[Dict[str, Any]] = None

# Initialize FastAPI app
app = FastAPI(
    title="Book Chatbot API",
    description="AI-powered chatbot for book recommendations and discussions",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer(auto_error=False)
API_KEY = os.getenv("CHATBOT_API_KEY", "demo-chatbot-key")

class UserIntent(Enum):
    """Enum định nghĩa các loại ý định của người dùng"""
    GREETING = "greeting"
    BOOK_RECOMMENDATION = "book_recommendation" 
    BOOK_INQUIRY = "book_inquiry"
    PRICE_CHECK = "price_check"
    STOCK_CHECK = "stock_check"
    GENERAL_CHAT = "general_chat"
    GOODBYE = "goodbye"

class AvailableTool(Enum):
    """Các tool có sẵn trong hệ thống"""
    CHAT_ONLY = "chat_only"
    CHAT_WITH_BOOKS = "chat_with_books"
    SEARCH_BOOKS = "search_books"
    CHECK_PRICE = "check_price"
    CHECK_STOCK = "check_stock"
    BOOK_CONTENT_LLM = "book_content_llm"  # Tool mới dùng LLM để trả lời nội dung sách

# Initialize Gemini AI
try:
    genai.configure(api_key=os.getenv('GEMINI_API_KEY', 'your-gemini-api-key'))
    llm_model = genai.GenerativeModel('gemini-2.5-flash')
    LLM_AVAILABLE = True
    logger.info("✅ Gemini LLM initialized successfully")
except Exception as e:
    logger.warning(f"⚠️ LLM initialization failed: {e}")
    llm_model = None
    LLM_AVAILABLE = False

def analyze_user_intent_with_llm(message: str) -> dict:
    """Sử dụng LLM để phân tích ý định và chọn tool phù hợp
    
    Returns:
        dict: {
            'intent': str,
            'confidence': float,
            'recommended_tool': str,
            'reasoning': str
        }
    """
    
    if not LLM_AVAILABLE or not llm_model:
        return _fallback_intent_analysis(message)
    
    prompt = f"""
Bạn là một AI assistant chuyên phân tích ý định của người dùng trong một hệ thống chatbot bán sách.

HÃY PHÂN TÍCH tin nhắn sau và xác định:
1. Ý định (intent) của người dùng 
2. Độ tin cậy (0.0-1.0)
3. Tool phù hợp nhất để xử lý
4. Lý do tại sao chọn tool đó

Tin nhắn: "{message}"

Các intent có thể:
- greeting: Chào hỏi, xã giao
- goodbye: Tạm biệt
- book_recommendation: Yêu cầu gợi ý sách
- book_inquiry: Hỏi thông tin về sách cụ thể
- price_check: Kiểm tra giá sách
- stock_check: Kiểm tra tồn kho
- general_chat: Trò chuyện thông thường

Các tool có sẵn:
- chat_only: Chat thông thường, không cần sách
- chat_with_books: Chat + đề xuất sách
- search_books: Tìm kiếm sách cụ thể
- check_price: Kiểm tra giá
- check_stock: Kiểm tra kho
- book_content_llm: Trả lời nội dung sách bằng LLM

TRẢ LỜI bằng JSON format:
{{
    "intent": "intent_name",
    "confidence": 0.85,
    "recommended_tool": "tool_name", 
    "reasoning": "Giải thích ngắn gọn tại sao chọn intent và tool này"
}}
"""
    
    try:
        response = llm_model.generate_content(prompt)
        result_text = response.text.strip()
        
        # Log raw LLM response for debugging
        logger.info(f"🤖 Raw LLM Response:\n{result_text}")
        
        # Extract JSON từ response
        if '```json' in result_text:
            json_start = result_text.find('```json') + 7
            json_end = result_text.find('```', json_start)
            result_text = result_text[json_start:json_end].strip()
        elif '{' in result_text and '}' in result_text:
            json_start = result_text.find('{')
            json_end = result_text.rfind('}') + 1
            result_text = result_text[json_start:json_end]
        
        analysis = json.loads(result_text)
        
        # Validate và normalize
        if 'intent' not in analysis or 'recommended_tool' not in analysis:
            raise ValueError("Missing required fields in LLM response")
        
        analysis['confidence'] = max(0.0, min(1.0, analysis.get('confidence', 0.7)))
        analysis['raw_llm_response'] = response.text.strip()  # Thêm raw response vào kết quả
        
        logger.info(f"🤖 LLM Analysis: {analysis['intent']} -> {analysis['recommended_tool']} ({analysis['confidence']:.2f})")
        return analysis
        
    except Exception as e:
        logger.warning(f"⚠️ LLM analysis failed: {e}")
        return _fallback_intent_analysis(message)

def _fallback_intent_analysis(message: str) -> dict:
    """Fallback analysis khi LLM không khả dụng"""
    message_lower = message.lower().strip()
    
    # Simple keyword-based fallback
    if any(word in message_lower for word in ['chào', 'hello', 'hi', 'xin chào']):
        return {
            'intent': 'greeting',
            'confidence': 0.8,
            'recommended_tool': 'chat_only',
            'reasoning': 'Detected greeting keywords'
        }
    
    elif any(word in message_lower for word in ['bye', 'tạm biệt', 'goodbye']):
        return {
            'intent': 'goodbye', 
            'confidence': 0.8,
            'recommended_tool': 'chat_only',
            'reasoning': 'Detected goodbye keywords'
        }
    
    elif any(word in message_lower for word in ['gợi ý', 'recommend', 'đề xuất', 'sách hay']):
        return {
            'intent': 'book_recommendation',
            'confidence': 0.7,
            'recommended_tool': 'chat_with_books',
            'reasoning': 'Detected recommendation request'
        }
    
    elif any(word in message_lower for word in ['giá', 'price', 'bao nhiều', 'cost']):
        return {
            'intent': 'price_check',
            'confidence': 0.6,
            'recommended_tool': 'check_price',
            'reasoning': 'Detected price inquiry'
        }
    
    elif any(word in message_lower for word in ['còn', 'hết', 'stock', 'available']):
        return {
            'intent': 'stock_check',
            'confidence': 0.6,
            'recommended_tool': 'check_stock', 
            'reasoning': 'Detected stock inquiry'
        }
    
    elif any(word in message_lower for word in ['nội dung', 'nói về', 'tóm tắt', 'cốt truyện', 'content', 'about']):
        return {
            'intent': 'book_inquiry',
            'confidence': 0.7,
            'recommended_tool': 'book_content_llm',
            'reasoning': 'Detected book content inquiry - use LLM to answer'
        }
    
    elif any(word in message_lower for word in ['sách', 'book', 'cuốn']):
        return {
            'intent': 'book_inquiry',
            'confidence': 0.6,
            'recommended_tool': 'search_books',
            'reasoning': 'Detected book-related query'
        }
    
    else:
        return {
            'intent': 'general_chat',
            'confidence': 0.5,
            'recommended_tool': 'chat_only',
            'reasoning': 'No specific pattern detected'
        }

def generate_book_content_llm_response(message: str) -> str:
    """Tool riêng để LLM trả lời về nội dung sách"""
    
    if not LLM_AVAILABLE or not llm_model:
        return "Tôi cần LLM để trả lời về nội dung sách, nhưng hiện tại LLM không khả dụng. Xin lỗi vì sự bất tiện này."
    
    try:
        content_prompt = f"""
Bạn là một chuyên gia về sách. Hãy trả lời ngắn gọn về nội dung sách.

Câu hỏi: "{message}"

Hãy trả lời theo format đơn giản (KHÔNG dùng icon hoặc markdown):

[Tên sách] của [Tác giả]:

[Mô tả ngắn gọn về nội dung chính trong 2-3 câu. Tập trung vào cốt truyện và chủ đề chính.]

Thể loại: [thể loại sách]

Nếu không biết chính xác về cuốn sách, hãy nói rõ.
"""
        response = llm_model.generate_content(content_prompt)
        return response.text.strip()
        
    except Exception as e:
        logger.warning(f"⚠️ LLM book content generation failed: {e}")
        return f"Xin lỗi, tôi gặp lỗi khi tạo câu trả lời về nội dung sách. Lỗi: {str(e)}"


def extract_book_name_from_message(message: str) -> Optional[str]:
    """Trích xuất tên sách từ message của người dùng"""
    
    # Các pattern để detect tên sách
    import re
    
    # Pattern cho "sách [tên sách]"
    patterns = [
        r'sách\s+([^?.,!]+)',
        r'cuốn\s+([^?.,!]+)',
        r'về\s+cuốn\s+([^?.,!]+)',
        r'của\s+sách\s+([^?.,!]+)',
        r'book\s+([^?.,!]+)'
    ]
    
    message_lower = message.lower()
    
    for pattern in patterns:
        match = re.search(pattern, message_lower)
        if match:
            book_name = match.group(1).strip()
            # Loại bỏ các từ không cần thiết
            book_name = re.sub(r'\s+(nói về|là gì|như thế nào|bao nhiều|có|không).*', '', book_name)
            return book_name.strip()
    
    # Nếu không match pattern nào, tìm tên sách phổ biến
    common_books = ['bạch dạ hành', 'đắc nhân tâm', 'nhà giả kim', 'harry potter', 'conan', 'doraemon']
    for book in common_books:
        if book in message_lower:
            return book
    
    return None
    

def should_return_books_from_analysis(analysis: dict) -> bool:
    """Quyết định có nên trả về sách dựa trên phân tích LLM"""
    
    recommended_tool = analysis.get('recommended_tool', '')
    confidence = analysis.get('confidence', 0.0)
    
    # Tools cần trả về danh sách sách (không bao gồm book_content_llm)
    book_tools = {
        'chat_with_books',
        'search_books', 
        'check_price',
        'check_stock'
    }
    
    # Trả về sách khi LLM recommend tool liên quan sách và confidence đủ cao
    # book_content_llm không trả về danh sách sách
    return recommended_tool in book_tools and confidence >= 0.5

def verify_api_key(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Verify API key authentication"""
    if not credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    if credentials.credentials != API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    return credentials.credentials

def get_optional_auth(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Optional authentication for public endpoints"""
    return credentials.credentials if credentials else None

@app.get("/", response_model=APIResponse)
async def root():
    """API root endpoint with basic information"""
    return APIResponse(
        status="success",
        message="Book Chatbot API is running",
        data={
            "version": "1.0.0",
            "docs": "/docs",
            "health": "/health",
            "endpoints": {
                "chat": "/chat",
                "chat_stream": "/chat/stream"
            },
            "chatbot_available": chatbot is not None
        }
    )

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy" if chatbot is not None else "partial",
        "timestamp": datetime.now().isoformat(),
        "services": {
            "chatbot": chatbot is not None,
            "chatbot_available": CHATBOT_AVAILABLE
        },
        "message": "Chatbot ready" if chatbot else "Chatbot unavailable"
    }

@app.post("/chat", response_model=ChatResponse)
async def chat_with_bot(
    request: ChatRequest,
    auth: str = Depends(get_optional_auth)
):
    """Chat with the book recommendation bot"""
    
    start_time = datetime.now()
    
    try:
        if not chatbot:
            raise HTTPException(
                status_code=503,
                detail="Chatbot service unavailable"
            )
        
        logger.info(f"💬 Processing chat message: {request.message[:50]}...")
        
        # Phân tích ý định và chọn tool bằng LLM
        llm_analysis = analyze_user_intent_with_llm(request.message)
        should_get_books = should_return_books_from_analysis(llm_analysis)
        
        logger.info(f"🤖 LLM Analysis: {llm_analysis['intent']} -> {llm_analysis['recommended_tool']}")
        logger.info(f"📊 Confidence: {llm_analysis['confidence']:.2f}")
        logger.info(f"📚 Should return books: {should_get_books}")
        logger.info(f"💡 Reasoning: {llm_analysis['reasoning']}")
        # Get response from chatbot based on intent and tool recommendation
        recommended_tool = llm_analysis.get('recommended_tool', 'chat_only')
        
        if recommended_tool == 'book_content_llm':
            # Tool riêng: LLM trả lời về nội dung sách
            response_text = generate_book_content_llm_response(request.message)
            books = []  # Không trả về danh sách sách cho tool này
            
        elif hasattr(chatbot, 'chat_with_books') and should_get_books:
            # Các tool khác cần sách từ chatbot
            chat_result = chatbot.chat_with_books(request.message)
            response_text = chat_result.get('response', '')
            books_data = chat_result.get('books', [])
            
            # Convert to BookInfo format with full information
            books = []
            for book in books_data[:5]:  # Top 5 books
                book_info = BookInfo(
                    title=book.get('title', 'Unknown Title'),
                    author=book.get('author', 'Unknown Author'),
                    category=book.get('category'),
                    current_price_vnd=book.get('current_price_vnd'),
                    original_price_vnd=book.get('original_price_vnd'),
                    rating=book.get('rating'),
                    reviews=book.get('reviews'),
                    pages=book.get('pages'),
                    publisher=book.get('publisher'),
                    quantity=book.get('quantity'),
                    similarity_score=book.get('similarity_score'),
                    image_url=book.get('cover_link'),  # Sử dụng cover_link từ enhanced RAG chatbot
                    description=book.get('description'),
                    isbn=book.get('isbn')
                )
                books.append(book_info)
                
        else:
            # Sử dụng chat thông thường cho các câu hỏi không liên quan sách
            response_text = chatbot.chat(request.message) if chatbot else "Hello! How can I help you with books?"
            books = []
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        logger.info(f"✅ Chat response generated in {processing_time:.2f}ms")
        
        return ChatResponse(
            status="success",
            response=str(response_text),
            conversation_id=request.conversation_id,
            books=books if books else None,
            response_time_ms=round(processing_time, 2)
        )
        
    except Exception as e:
        logger.error(f"❌ Chat error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Chat processing failed: {str(e)}"
        )

@app.post("/chat/simple")
async def simple_chat(
    request: ChatRequest,
    auth: str = Depends(get_optional_auth)
):
    """Simple chat endpoint that takes a JSON request with message"""
    
    try:
        if not chatbot:
            # Fallback response when chatbot is not available
            return {
                "status": "success",
                "response": f"I received your message: '{request.message}'. However, the full chatbot is currently unavailable. This is a simple response service.",
                "chatbot_available": False
            }
        
        response_text = chatbot.chat(request.message)
        
        return {
            "status": "success",
            "response": str(response_text),
            "chatbot_available": True
        }
        
    except Exception as e:
        logger.error(f"❌ Simple chat error: {e}")
        return {
            "status": "error",
            "response": f"Sorry, I encountered an error: {str(e)}",
            "chatbot_available": False
        }

@app.get("/chat/history/{conversation_id}")
async def get_chat_history(
    conversation_id: str,
    auth: str = Depends(verify_api_key)
):
    """Get chat history for a conversation (requires authentication)"""
    
    # This would typically fetch from a database
    # For now, return a placeholder response
    return {
        "status": "success",
        "conversation_id": conversation_id,
        "history": [],
        "message": "Chat history feature not yet implemented"
    }

@app.delete("/chat/history/{conversation_id}")
async def clear_chat_history(
    conversation_id: str,
    auth: str = Depends(verify_api_key)
):
    """Clear chat history for a conversation (requires authentication)"""
    
    return {
        "status": "success",
        "message": f"History cleared for conversation {conversation_id}"
    }

@app.post("/chat/analyze-intent")
async def analyze_intent(
    request: ChatRequest,
    auth: str = Depends(get_optional_auth)
):
    """Analyze user intent for debugging and testing"""
    
    try:
        llm_analysis = analyze_user_intent_with_llm(request.message)
        should_get_books = should_return_books_from_analysis(llm_analysis)
        
        return {
            "status": "success",
            "message": request.message,
            "analysis": {
                "intent": llm_analysis['intent'],
                "confidence": round(llm_analysis['confidence'], 3),
                "recommended_tool": llm_analysis['recommended_tool'],
                "should_return_books": should_get_books,
                "reasoning": llm_analysis['reasoning'],
                "explanation": f"Intent '{llm_analysis['intent']}' với tool '{llm_analysis['recommended_tool']}' (tin cậy: {llm_analysis['confidence']:.1%})"
            }
        }
        
    except Exception as e:
        logger.error(f"❌ Intent analysis error: {e}")
        return {
            "status": "error",
            "message": f"Lỗi phân tích ý định: {str(e)}"
        }

@app.get("/chat/stats")
async def get_chat_stats(auth: str = Depends(verify_api_key)):
    """Get chatbot statistics (requires authentication)"""
    
    return {
        "status": "success",
        "stats": {
            "total_conversations": 0,
            "total_messages": 0,
            "uptime": "N/A",
            "chatbot_version": "1.0.0"
        },
        "message": "Statistics feature not yet implemented"
    }

if __name__ == "__main__":
    # Configure for development
    port = int(os.getenv("PORT", 8000))
    host = os.getenv("HOST", "0.0.0.0")
    
    logger.info(f"🤖 Starting Book Chatbot API on {host}:{port}")
    logger.info(f"📖 API Documentation: http://{host}:{port}/docs")
    logger.info(f"🔑 API Key: {API_KEY}")
    
    uvicorn.run(
        "chatbot_server:app",
        host=host,
        port=port,
        reload=True,
        log_level="info"
    )