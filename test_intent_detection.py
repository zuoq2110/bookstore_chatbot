#!/usr/bin/env python3
"""
Test Intent Detection System
Script để test hệ thống phân tích ý định người dùng
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from chatbot_server import analyze_user_intent_with_llm, should_return_books_from_analysis

def test_intent_detection():
    """Test các trường hợp intent detection khác nhau"""
    
    test_cases = [
        # Greeting cases
        ("xin chào", "greeting"),
        ("hello", "greeting"),
        ("chào bạn", "greeting"),
        ("good morning", "greeting"),
        
        # Book recommendation cases  
        ("gợi ý sách hay cho tôi", "book_recommendation"),
        ("recommend me some books", "book_recommendation"),
        ("sách nào hay nhất", "book_recommendation"),
        ("tôi muốn đọc tiểu thuyết tình cảm", "book_recommendation"),
        ("top 5 cuốn sách bestseller", "book_recommendation"),
        
        # Book inquiry cases
        ("thông tin về cuốn sách Đắc Nhân Tâm", "book_inquiry"),
        ("tác giả của sách Harry Potter là ai", "book_inquiry"),
        ("review sách Nhà Giả Kim", "book_inquiry"),
        
        # Price check cases
        ("giá sách Doraemon bao nhiều", "price_check"),
        ("how much does this book cost", "price_check"),
        ("sách này giá tiền là gì", "price_check"),
        
        # Stock check cases
        ("sách Conan còn hàng không", "stock_check"),
        ("cuốn này có sẵn không", "stock_check"),
        ("hết hàng rồi à", "stock_check"),
        
        # Goodbye cases
        ("bye bye", "goodbye"),
        ("tạm biệt", "goodbye"),
        ("chào tạm biệt", "goodbye"),
        
        # General chat cases
        ("bạn có khỏe không", "general_chat"),
        ("hôm nay thời tiết thế nào", "general_chat"),
        ("cảm ơn bạn", "general_chat"),
    ]
    
    print("🧪 Testing Intent Detection System")
    print("=" * 60)
    
    correct_predictions = 0
    total_tests = len(test_cases)
    
    for i, (message, expected_intent) in enumerate(test_cases, 1):
        llm_analysis = analyze_user_intent_with_llm(message)
        should_get_books = should_return_books_from_analysis(llm_analysis)
        
        predicted_intent = llm_analysis['intent']
        confidence = llm_analysis['confidence']
        recommended_tool = llm_analysis['recommended_tool']
        
        is_correct = predicted_intent == expected_intent
        if is_correct:
            correct_predictions += 1
            status = "✅"
        else:
            status = "❌"
        
        print(f"{status} Test {i:2d}: '{message}'")
        print(f"    Expected: {expected_intent}")
        print(f"    Predicted: {predicted_intent} (confidence: {confidence:.2f})")
        print(f"    Tool: {recommended_tool}")
        print(f"    Books needed: {should_get_books}")
        print(f"    Reasoning: {llm_analysis.get('reasoning', 'N/A')}")
        print()
    
    accuracy = (correct_predictions / total_tests) * 100
    print("=" * 60)
    print(f"📊 Accuracy: {correct_predictions}/{total_tests} ({accuracy:.1f}%)")
    
    if accuracy >= 80:
        print("🎉 Excellent! Intent detection system is working well.")
    elif accuracy >= 60:
        print("👍 Good! Some improvements might be needed.")
    else:
        print("⚠️  Needs improvement. Consider refining patterns.")
    
    return accuracy

def interactive_test():
    """Test tương tác với người dùng"""
    print("\n🎯 Interactive Intent Testing")
    print("Type messages to test intent detection (type 'quit' to exit)")
    print("-" * 50)
    
    while True:
        message = input("\nYour message: ").strip()
        
        if message.lower() in ['quit', 'exit', 'q']:
            print("👋 Goodbye!")
            break
        
        if not message:
            continue
        
        llm_analysis = analyze_user_intent_with_llm(message)
        should_get_books = should_return_books_from_analysis(llm_analysis)
        
        print(f"🎯 Intent: {llm_analysis['intent']}")
        print(f"📊 Confidence: {llm_analysis['confidence']:.2f} ({llm_analysis['confidence']*100:.1f}%)")
        print(f"🔧 Recommended Tool: {llm_analysis['recommended_tool']}")
        print(f"📚 Return books: {should_get_books}")
        print(f"💭 Reasoning: {llm_analysis['reasoning']}")
        
        # Giải thích
        if should_get_books:
            print("💡 This message will trigger book recommendations/info")
        else:
            print("💡 This message will use general chat (no books)")

if __name__ == "__main__":
    # Chạy automated tests
    accuracy = test_intent_detection()
    
    # Nếu accuracy tốt, chạy interactive test
    if accuracy >= 70:
        try:
            interactive_test()
        except KeyboardInterrupt:
            print("\n👋 Test interrupted by user")
    else:
        print("\n⚠️  Accuracy too low for interactive testing. Please improve the model first.")