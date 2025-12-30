#!/usr/bin/env python3
"""
Demo LLM-powered Intent Detection
Test hệ thống phân tích ý định bằng LLM
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from chatbot_server import analyze_user_intent_with_llm, should_return_books_from_analysis

def demo_llm_intent():
    """Demo hệ thống LLM intent detection"""
    
    print("🤖 Demo: LLM-Powered Intent Detection System")
    print("=" * 60)
    
    # Các test case đa dạng
    demo_messages = [
        "xin chào bạn",
        "gợi ý cho tôi vài cuốn sách hay về khoa học",
        "sách Đắc Nhân Tâm có giá bao nhiêu vậy?",
        "còn hàng sách Harry Potter không?",
        "tác giả của Novel Sherlock Holmes là ai?",
        "tôi muốn tìm sách về lập trình Python",
        "hôm nay trời đẹp quá",
        "cảm ơn bạn nhiều",
        "tạm biệt và hẹn gặp lại",
        "top 3 cuốn tiểu thuyết trinh thám hay nhất",
        "sách này có review tốt không?",
        "cuốn The Alchemist còn trong kho không?"
    ]
    
    print("Đang test với các tin nhắn mẫu...\n")
    
    for i, message in enumerate(demo_messages, 1):
        print(f"📝 Test {i:2d}: \"{message}\"")
        print("-" * 50)
        
        try:
            # Phân tích bằng LLM
            analysis = analyze_user_intent_with_llm(message)
            should_books = should_return_books_from_analysis(analysis)
            
            print(f"🎯 Intent: {analysis['intent']}")
            print(f"🔧 Tool: {analysis['recommended_tool']}")
            print(f"📊 Confidence: {analysis['confidence']:.2f} ({analysis['confidence']*100:.1f}%)")
            print(f"📚 Need books: {'Yes' if should_books else 'No'}")
            print(f"💭 Reasoning: {analysis['reasoning']}")
            
            # Màu sắc cho kết quả
            confidence = analysis['confidence']
            if confidence >= 0.8:
                confidence_level = "🟢 High"
            elif confidence >= 0.6:
                confidence_level = "🟡 Medium"
            else:
                confidence_level = "🔴 Low"
            
            print(f"📈 Confidence Level: {confidence_level}")
            
        except Exception as e:
            print(f"❌ Error: {e}")
        
        print("\n")
    
    print("=" * 60)
    print("✨ Demo completed! LLM-powered intent detection provides:")
    print("  • More flexible and context-aware analysis")
    print("  • Detailed reasoning for each decision")
    print("  • Specific tool recommendations")
    print("  • Better handling of edge cases")
    print("  • No hard-coded keyword dependencies")

def interactive_demo():
    """Demo tương tác"""
    print("\n🎮 Interactive LLM Intent Testing")
    print("Type your messages to see how LLM analyzes them!")
    print("(Type 'quit' to exit)")
    print("-" * 50)
    
    while True:
        try:
            message = input("\n💬 Your message: ").strip()
            
            if message.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            if not message:
                continue
            
            print("🤖 LLM analyzing...")
            analysis = analyze_user_intent_with_llm(message)
            should_books = should_return_books_from_analysis(analysis)
            
            print(f"\n📋 Analysis Results:")
            print(f"   🎯 Intent: {analysis['intent']}")
            print(f"   🔧 Tool: {analysis['recommended_tool']}")
            print(f"   📊 Confidence: {analysis['confidence']:.3f}")
            print(f"   📚 Books needed: {'✅' if should_books else '❌'}")
            print(f"   💭 Reasoning: {analysis['reasoning']}")
            
        except KeyboardInterrupt:
            print("\n👋 Interrupted by user. Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error occurred: {e}")

if __name__ == "__main__":
    # Chạy demo tự động
    demo_llm_intent()
    
    # Hỏi có muốn chạy interactive demo không
    try:
        choice = input("\n🤔 Do you want to try interactive testing? (y/n): ").strip().lower()
        if choice in ['y', 'yes', 'có', 'c']:
            interactive_demo()
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")