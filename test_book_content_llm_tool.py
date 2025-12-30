#!/usr/bin/env python3
"""
Test Book Content LLM Tool
Test tool mới dùng LLM để trả lời nội dung sách
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_book_content_llm_tool():
    """Test tool LLM cho nội dung sách"""
    
    print("🤖 Test: Book Content LLM Tool")
    print("=" * 70)
    
    try:
        from chatbot_server import (
            analyze_user_intent_with_llm, 
            should_return_books_from_analysis,
            generate_book_content_llm_response
        )
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return
    
    # Test cases đa dạng về nội dung sách
    test_questions = [
        # Câu hỏi về nội dung - nên dùng book_content_llm
        "Sách Bạch Dạ Hành nói về gì?",
        "Nội dung chính của cuốn Đắc Nhân Tâm là gì?",
        "Tóm tắt sách Harry Potter cho tôi",
        "Cốt truyện của Nhà Giả Kim như thế nào?",
        
        # Câu hỏi khác - không nên dùng book_content_llm  
        "Gợi ý sách hay cho tôi",
        "Giá sách Conan bao nhiều?",
        "Còn sách Doraemon không?",
        "Tôi muốn mua sách trinh thám",
    ]
    
    print("🔍 Testing Intent Analysis and Tool Selection:")
    print("-" * 60)
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n📝 Test {i}: \"{question}\"")
        print("─" * 50)
        
        try:
            # Phân tích intent
            analysis = analyze_user_intent_with_llm(question)
            should_books = should_return_books_from_analysis(analysis)
            
            intent = analysis['intent']
            tool = analysis['recommended_tool']
            confidence = analysis['confidence']
            
            print(f"   🎯 Intent: {intent}")
            print(f"   🔧 Tool: {tool}")
            print(f"   📊 Confidence: {confidence:.3f}")
            print(f"   📚 Return books: {'Yes' if should_books else 'No'}")
            print(f"   💭 Reasoning: {analysis['reasoning']}")
            
            # Đánh giá kết quả
            if tool == 'book_content_llm':
                print(f"   ✅ USING LLM CONTENT TOOL")
                
                # Test LLM response
                print(f"   🤖 Testing LLM response...")
                llm_response = generate_book_content_llm_response(question)
                print(f"   📖 LLM Response preview: {llm_response[:100]}...")
                
            elif should_books:
                print(f"   📚 USING REGULAR CHATBOT WITH BOOKS")
            else:
                print(f"   💬 USING REGULAR CHAT")
                
        except Exception as e:
            print(f"   ❌ Error: {e}")

def interactive_tool_test():
    """Test tương tác để kiểm tra tool selection"""
    
    print("\n\n🎯 Interactive Tool Selection Test")
    print("Hỏi các câu khác nhau để xem tool nào được chọn")
    print("(Gõ 'quit' để thoát)")
    print("-" * 60)
    
    try:
        from chatbot_server import (
            analyze_user_intent_with_llm,
            should_return_books_from_analysis, 
            generate_book_content_llm_response
        )
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return
    
    while True:
        try:
            question = input("\n❓ Your question: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            if not question:
                continue
            
            print("\n🤖 Analyzing...")
            analysis = analyze_user_intent_with_llm(question)
            should_books = should_return_books_from_analysis(analysis)
            tool = analysis['recommended_tool']
            
            print(f"\n📋 Analysis:")
            print(f"   🎯 Intent: {analysis['intent']}")
            print(f"   🔧 Tool: {tool}")
            print(f"   📊 Confidence: {analysis['confidence']:.3f}")
            print(f"   📚 Books: {'Yes' if should_books else 'No'}")
            print(f"   💭 Reasoning: {analysis['reasoning']}")
            
            # Nếu là tool LLM, test thử response
            if tool == 'book_content_llm':
                print(f"\n🤖 Testing LLM Content Response:")
                print("─" * 50)
                llm_response = generate_book_content_llm_response(question)
                print(llm_response)
            else:
                print(f"\n💡 This would use: {tool}")
            
        except KeyboardInterrupt:
            print("\n👋 Interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    # Chạy test tự động
    test_book_content_llm_tool()
    
    # Hỏi có muốn interactive test không
    try:
        choice = input("\n🤔 Muốn test interactive không? (y/n): ").strip().lower()
        if choice in ['y', 'yes', 'có', 'c']:
            interactive_tool_test()
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")