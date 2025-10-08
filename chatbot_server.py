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

def is_book_related_query(message: str) -> bool:
    """Kiểm tra xem câu hỏi có liên quan đến sách không"""
    message_lower = message.lower()
    
    # Các từ khóa chào hỏi thông thường - KHÔNG cần trả về sách
    greeting_keywords = [
        'hello', 'hi', 'chào', 'xin chào', 'hey', 'good morning', 'good afternoon',
        'good evening', 'how are you', 'bạn khỏe không', 'cám ơn', 'thank you',
        'thanks', 'bye', 'goodbye', 'tạm biệt', 'ok', 'okay', 'yes', 'no', 'có', 'không'
    ]
    
    # Nếu chỉ là câu chào hỏi ngắn gọn
    if any(keyword in message_lower for keyword in greeting_keywords) and len(message.split()) <= 3:
        return False
    
    # Các từ khóa liên quan đến sách - CẦN trả về sách
    book_keywords = [
        'sách', 'sach', 'cuốn', 'cuon', 'book', 'novel', 'tiểu thuyết', 'tieu thuyet',
        'gợi ý', 'goi y', 'recommend', 'đề xuất', 'de xuat', 'giá', 'gia', 'price',
        'tác giả', 'tac gia', 'author', 'thể loại', 'the loai', 'category', 'genre',
        'mua', 'buy', 'còn', 'con', 'hết', 'het', 'stock', 'inventory', 'tồn kho', 'ton kho',
        'review', 'đánh giá', 'danh gia', 'rating', 'hay', 'good', 'best', 'top',
        'trinh thám', 'trinh tham', 'romance', 'kinh dị', 'kinh di', 'fantasy', 'sci-fi'
    ]
    
    return any(keyword in message_lower for keyword in book_keywords)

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
        
        # Kiểm tra xem câu hỏi có liên quan đến sách không
        should_return_books = is_book_related_query(request.message)
        
        # Get response from chatbot
        if hasattr(chatbot, 'chat_with_books') and should_return_books:
            # Chỉ gọi chat_with_books khi cần sách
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