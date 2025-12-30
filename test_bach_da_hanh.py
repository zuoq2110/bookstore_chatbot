#!/usr/bin/env python3
"""
Test specific questions about "Bạch Dạ Hành" book
Test câu hỏi cụ thể về sách Bạch Dạ Hành
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from chatbot_server import analyze_user_intent_with_llm, should_return_books_from_analysis

def test_bach_da_hanh_questions():
    """Test các câu hỏi khác nhau về sách Bạch Dạ Hành"""
    
    print("📚 Test: Câu hỏi về sách 'Bạch Dạ Hành'")
    print("=" * 60)
    
    # Các câu hỏi khác nhau về sách Bạch Dạ Hành
    bach_da_hanh_questions = [
        # Câu hỏi về nội dung
        "Sách Bạch Dạ Hành nói về gì?",
        
        # Câu hỏi về tác giả
        "Tác giả của sách Bạch Dạ Hành là ai?",
        
        # Câu hỏi về thể loại
        "Bạch Dạ Hành thuộc thể loại gì?",
        
        # Câu hỏi về giá
        "Giá sách Bạch Dạ Hành bao nhiều?",
        "Bạch Dạ Hành còn hàng không?",
        
        # Câu hỏi phức tạp
        "Tôi muốn đọc Bạch Dạ Hành, cho tôi biết thông tin về cuốn sách này"
    ]
    
    print(f"Đang test {len(bach_da_hanh_questions)} câu hỏi về sách Bạch Dạ Hành...\n")
    
    for i, question in enumerate(bach_da_hanh_questions, 1):
        print(f"❓ Question {i:2d}: \"{question}\"")
        print("-" * 50)
        
        try:
            # Phân tích bằng hệ thống LLM/Fallback
            analysis = analyze_user_intent_with_llm(question)
            should_books = should_return_books_from_analysis(analysis)
            
            # Phân loại kết quả
            intent = analysis['intent']
            tool = analysis['recommended_tool']
            confidence = analysis['confidence']
            
            # Xác định màu sắc cho intent
            intent_color = {
                'book_inquiry': '🔍',
                'book_recommendation': '💡', 
                'price_check': '💰',
                'stock_check': '📦',
                'general_chat': '💬',
                'greeting': '👋',
                'goodbye': '👋'
            }
            
            # Xác định màu sắc cho tool
            tool_color = {
                'search_books': '🔎',
                'chat_with_books': '📚',
                'check_price': '💵',
                'check_stock': '📦',
                'chat_only': '💭'
            }
            
            print(f"   {intent_color.get(intent, '❓')} Intent: {intent}")
            print(f"   {tool_color.get(tool, '🔧')} Tool: {tool}")
            print(f"   📊 Confidence: {confidence:.3f} ({confidence*100:.1f}%)")
            print(f"   📖 Books: {'✅ Yes' if should_books else '❌ No'}")
            print(f"   💭 Reasoning: {analysis['reasoning']}")
            
            # Đánh giá kết quả
            if intent in ['book_inquiry', 'price_check', 'stock_check'] and should_books:
                result_status = "✅ CORRECT"
            elif intent == 'book_recommendation' and should_books:
                result_status = "✅ ACCEPTABLE"  
            elif intent == 'general_chat' and not should_books:
                result_status = "⚠️  SUBOPTIMAL"
            else:
                result_status = "❌ INCORRECT"
            
            print(f"   🎯 Assessment: {result_status}")
            
        except Exception as e:
            print(f"   ❌ Error: {e}")
        
        print()
    
    print("=" * 60)
    print("📊 Analysis Summary:")
    print("• Most questions should be classified as 'book_inquiry' or specific checks")
    print("• All book-related questions should return books (should_books = True)")
    print("• Complex questions should have higher confidence scores")
    print("• The system should distinguish between different types of book inquiries")

def interactive_bach_da_hanh_test():
    """Test tương tác với câu hỏi về Bạch Dạ Hành"""
    
    print("\n🎯 Interactive Test: Bạch Dạ Hành Questions")
    print("Ask any question about 'Bạch Dạ Hành' book!")
    print("(Type 'quit' to exit)")
    print("-" * 50)
    
    while True:
        try:
            question = input("\n❓ Your question about Bạch Dạ Hành: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("👋 Test completed!")
                break
            
            if not question:
                continue
            
            print("🤖 Analyzing your question...")
            analysis = analyze_user_intent_with_llm(question)
            should_books = should_return_books_from_analysis(analysis)
            
            print(f"\n📋 Analysis Results:")
            print(f"   🎯 Intent: {analysis['intent']}")
            print(f"   🔧 Tool: {analysis['recommended_tool']}")
            print(f"   📊 Confidence: {analysis['confidence']:.3f}")
            print(f"   📚 Books needed: {'✅' if should_books else '❌'}")
            print(f"   💭 Reasoning: {analysis['reasoning']}")
            
            # Đưa ra đánh giá
            if 'bạch dạ hành' in question.lower() or 'bach da hanh' in question.lower():
                if should_books and analysis['intent'] in ['book_inquiry', 'price_check', 'stock_check']:
                    print(f"   ✅ Good! System correctly identified this as a book-related question")
                else:
                    print(f"   ⚠️  System might need improvement for this type of question")
            else:
                print(f"   ℹ️  Note: Question doesn't mention 'Bạch Dạ Hành' explicitly")
            
        except KeyboardInterrupt:
            print("\n👋 Test interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error occurred: {e}")

if __name__ == "__main__":
    # Chạy test tự động
    test_bach_da_hanh_questions()
    
    # Hỏi có muốn chạy interactive test không
    try:
        choice = input("\n🤔 Do you want to try interactive testing? (y/n): ").strip().lower()
        if choice in ['y', 'yes', 'có', 'c']:
            interactive_bach_da_hanh_test()
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")