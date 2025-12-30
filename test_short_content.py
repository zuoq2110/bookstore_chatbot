#!/usr/bin/env python3
"""
Test Short Book Content Response
Test câu trả lời ngắn gọn về nội dung sách
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_short_book_content():
    """Test câu trả lời ngắn về nội dung sách"""
    
    print("Test: Short Book Content Response")
    print("=" * 50)
    
    try:
        from chatbot_server import generate_book_content_llm_response
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return
    
    # Test cases
    test_questions = [
        "Sách Bạch Dạ Hành nói về gì?",
        "Nội dung cuốn Đắc Nhân Tâm là gì?", 
        "Tóm tắt sách Harry Potter cho tôi",
        "Cốt truyện Nhà Giả Kim như thế nào?",
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n{i}. Question: {question}")
        print("-" * 40)
        
        try:
            response = generate_book_content_llm_response(question)
            print("Response:")
            print(response)
            print()
            
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    test_short_book_content()