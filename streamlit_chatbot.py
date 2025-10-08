#!/usr/bin/env python3
'''
Main chatbot application với Enhanced RAG và Gemini
'''

import streamlit as st
import sys
import os
from enhanced_rag_chatbot import EnhancedRAGChatbot

def main():
    st.set_page_config(
        page_title="📚 Book Recommendation RAG Chatbot",
        page_icon="📚",
        layout="wide"
    )
    
    st.title("📚 Book Recommendation RAG Chatbot")
    st.markdown("*Powered by Gemini AI và Vector Database*")
    
    # Sidebar with info
    with st.sidebar:
        st.header("ℹ️ Thông tin Chatbot")
        st.write("""
        🤖 **RAG Chatbot** sử dụng:
        - **Retrieval**: FAISS Vector Database 
        - **Embedding**: Sentence Transformers
        - **Generation**: Google Gemini AI
        - **Database**: 1,767+ cuốn sách
        """)
        
        # API Key setup
        st.header("🔑 Cấu hình")
        use_api = st.checkbox("Sử dụng Gemini API", value=True)
        
        if use_api:
            api_key = st.text_input(
                "Gemini API Key (tuỳ chọn):", 
                type="password",
                help="Nhập API key để sử dụng Gemini AI, hoặc để trống để dùng từ .env file"
            )
        else:
            api_key = None
            st.info("Sử dụng template responses")
    
    # Initialize chatbot
    @st.cache_resource
    def get_chatbot(api_key=None):
        return EnhancedRAGChatbot(gemini_api_key=api_key)
    
    try:
        if use_api and api_key:
            chatbot = get_chatbot(api_key)
        else:
            chatbot = get_chatbot()
        
        # Hiển thị trạng thái
        if hasattr(chatbot, 'use_gemini') and chatbot.use_gemini:
            st.success("✅ Gemini AI đã kết nối")
        else:
            st.warning("⚠️ Sử dụng template responses")
            
    except Exception as e:
        st.error(f"❌ Lỗi khởi tạo chatbot: {e}")
        return
    
    # Chat interface
    st.header("💬 Trò chuyện với Bot")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
        # Add welcome message
        welcome_msg = """
        Xin chào! 👋 Tôi là chatbot tư vấn sách thông minh.
        
        🔍 Tôi có thể giúp bạn:
        - Tìm sách theo thể loại
        - Gợi ý sách phù hợp
        - So sánh giá và đánh giá
        - Tư vấn sách cho người mới đọc
        
        Hãy hỏi tôi bất cứ điều gì về sách! 📚
        """
        st.session_state.messages.append({"role": "assistant", "content": welcome_msg})
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Hỏi tôi về sách..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Đang tìm kiếm và phân tích..."):
                try:
                    response = chatbot.chat(prompt)
                    st.markdown(response)
                    
                    # Add assistant response to chat history
                    st.session_state.messages.append({"role": "assistant", "content": response})
                    
                except Exception as e:
                    error_msg = f"Xin lỗi, có lỗi xảy ra: {e}"
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})
    
    # Clear chat button
    if st.button("🗑️ Xóa lịch sử chat"):
        st.session_state.messages = []
        st.rerun()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray;'>
        📚 Book Recommendation RAG Chatbot | 
        🤖 Powered by Gemini AI & Vector Search
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()