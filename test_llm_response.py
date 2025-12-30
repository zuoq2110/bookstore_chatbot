#!/usr/bin/env python3
"""
Test để xem câu trả lời cụ thể của LLM
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from chatbot_server import analyze_user_intent_with_llm, should_return_books_from_analysis

def test_llm_raw_response():
    """Test để xem raw response của LLM"""
    
    print("🤖 Test: LLM Raw Response cho câu hỏi về Bạch Dạ Hành")
    print("=" * 70)
    
    # Một số câu hỏi test
    test_questions = [
        "Sách Bạch Dạ Hành nói về gì?",
        "Tác giả của sách Bạch Dạ Hành là ai?",
        "Giá sách Bạch Dạ Hành bao nhiều?",
        "Còn sách Bạch Dạ Hành không?",
        "gợi ý cho tôi vài cuốn sách hay về trinh thám"
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n📝 Question {i}: \"{question}\"")
        print("-" * 50)
        
        try:
            analysis = analyze_user_intent_with_llm(question)
            
            # Hiển thị raw response nếu có
            if 'raw_llm_response' in analysis:
                print("🤖 RAW LLM RESPONSE:")
                print("┌" + "─" * 65 + "┐")
                for line in analysis['raw_llm_response'].split('\n'):
                    print(f"│ {line:<63} │")
                print("└" + "─" * 65 + "┘")
            
            print("\n📊 PARSED RESULT:")
            print(f"   Intent: {analysis['intent']}")
            print(f"   Tool: {analysis['recommended_tool']}")
            print(f"   Confidence: {analysis['confidence']:.3f}")
            print(f"   Reasoning: {analysis.get('reasoning', 'N/A')}")
            
            should_books = should_return_books_from_analysis(analysis)
            print(f"   Books needed: {'✅' if should_books else '❌'}")
            
        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()
        
        print("\n" + "=" * 70)

def interactive_llm_test():
    """Test tương tác để xem LLM response"""
    
    print("\n🎯 Interactive LLM Response Test")
    print("Nhập câu hỏi để xem raw response của LLM")
    print("(Gõ 'quit' để thoát)")
    print("-" * 50)
    
    while True:
        try:
            question = input("\n❓ Your question: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            if not question:
                continue
            
            print("\n🤖 LLM đang phân tích...")
            analysis = analyze_user_intent_with_llm(question)
            
            # Hiển thị raw response
            if 'raw_llm_response' in analysis:
                print("\n🎯 RAW LLM RESPONSE:")
                print("┌" + "─" * 60 + "┐")
                for line in analysis['raw_llm_response'].split('\n'):
                    print(f"│ {line:<58} │")
                print("└" + "─" * 60 + "┘")
            
            print(f"\n📊 PARSED ANALYSIS:")
            print(f"   🎯 Intent: {analysis['intent']}")
            print(f"   🔧 Tool: {analysis['recommended_tool']}")
            print(f"   📊 Confidence: {analysis['confidence']:.3f}")
            print(f"   💭 Reasoning: {analysis.get('reasoning', 'N/A')}")
            
        except KeyboardInterrupt:
            print("\n👋 Interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    # Chạy test tự động
    test_llm_raw_response()
    
    # Hỏi có muốn interactive test không
    try:
        choice = input("\n🤔 Muốn test interactive không? (y/n): ").strip().lower()
        if choice in ['y', 'yes', 'có', 'c']:
            interactive_llm_test()
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")