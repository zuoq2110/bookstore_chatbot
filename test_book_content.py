#!/usr/bin/env python3
"""
Test Book Content Response
Test tính năng trả lời nội dung sách cụ thể
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_book_content_questions():
    """Test câu hỏi về nội dung sách"""
    
    print("📚 Test: Câu trả lời nội dung sách cụ thể")
    print("=" * 70)
    
    # Import functions
    try:
        from chatbot_server import generate_book_content_response, extract_book_name_from_message
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return
    
    # Test cases cho việc extract tên sách
    extraction_tests = [
        ("Sách Bạch Dạ Hành nói về gì?", "bạch dạ hành"),
        ("Nội dung cuốn Đắc Nhân Tâm như thế nào?", "đắc nhân tâm"), 
        ("Tóm tắt sách Harry Potter cho tôi", "harry potter"),
        ("Cuốn Nhà Giả Kim có gì hay?", "nhà giả kim"),
        ("Về cuốn Conan thì sao?", "conan"),
    ]
    
    print("🔍 Testing Book Name Extraction:")
    print("-" * 50)
    
    for message, expected in extraction_tests:
        extracted = extract_book_name_from_message(message)
        status = "✅" if extracted == expected else "❌"
        print(f"{status} '{message}' -> '{extracted}' (expected: '{expected}')")
    
    print("\n📖 Testing Content Generation:")
    print("-" * 50)
    
    # Test cases cho content generation
    content_tests = [
        "Sách Bạch Dạ Hành nói về gì?",
        "Nội dung chính của cuốn Đắc Nhân Tâm là gì?", 
        "Tóm tắt sách Harry Potter cho tôi",
        "Cuốn Nhà Giả Kim có cốt truyện như thế nào?",
    ]
    
    for i, question in enumerate(content_tests, 1):
        print(f"\n📝 Test {i}: \"{question}\"")
        print("─" * 60)
        
        try:
            response = generate_book_content_response(question)
            print("🤖 Response:")
            print(response)
            print()
            
        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()

def interactive_content_test():
    """Test tương tác cho content response"""
    
    print("\n🎯 Interactive Content Test")
    print("Hỏi về nội dung sách để xem câu trả lời cụ thể")
    print("(Gõ 'quit' để thoát)")
    print("-" * 50)
    
    try:
        from chatbot_server import generate_book_content_response
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return
    
    while True:
        try:
            question = input("\n📚 Hỏi về nội dung sách: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            if not question:
                continue
            
            print("\n🤖 Đang tạo câu trả lời về nội dung...")
            response = generate_book_content_response(question)
            
            print(f"\n📖 Response:")
            print("┌" + "─" * 65 + "┐")
            for line in response.split('\n'):
                print(f"│ {line:<63} │")
            print("└" + "─" * 65 + "┘")
            
        except KeyboardInterrupt:
            print("\n👋 Interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    # Chạy test tự động
    test_book_content_questions()
    
    # Hỏi có muốn interactive test không
    try:
        choice = input("\n🤔 Muốn test interactive không? (y/n): ").strip().lower()
        if choice in ['y', 'yes', 'có', 'c']:
            interactive_content_test()
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")