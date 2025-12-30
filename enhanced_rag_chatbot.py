import os
import json
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from typing import List, Dict, Any, Optional
import google.generativeai as genai
import google.ai.generativelanguage as glm
from dotenv import load_dotenv
import unicodedata
import re

# Load environment variables
load_dotenv()

def remove_accents(text: str) -> str:
    """Loại bỏ dấu tiếng Việt"""
    # Chuẩn hóa unicode
    text = unicodedata.normalize('NFD', text)
    # Loại bỏ dấu
    text = ''.join(char for char in text if unicodedata.category(char) != 'Mn')
    return text.lower()

class EnhancedRAGChatbot:
    def __init__(self, vector_db_path: str = "./vector_db", gemini_api_key: Optional[str] = None):
        """
        Khởi tạo Enhanced RAG Chatbot với Google Gemini support
        
        Args:
            vector_db_path: Đường dẫn đến vector database
            gemini_api_key: Google Gemini API key (optional)
        """
        self.vector_db_path = vector_db_path
        self.model = None
        self.index = None
        self.books_df = None
        self.metadata = None
        self.conversation_history = []
        
        # Gemini setup
        self.use_gemini = False
        if gemini_api_key:
            try:
                genai.configure(api_key=gemini_api_key)
                self.gemini_model = genai.GenerativeModel('gemini-2.5-flash')
                self.use_gemini = True
                print("✅ Google Gemini API được kích hoạt")
            except Exception as e:
                print(f"⚠️ Không thể kích hoạt Gemini API: {e}")
                self.use_gemini = False
        else:
            # Thử sử dụng environment variable
            api_key = os.getenv('GEMINI_API_KEY')
            if api_key:
                try:
                    genai.configure(api_key=api_key)
                    # Khởi tạo model với function calling
                    try:
                        self.gemini_model = genai.GenerativeModel(
                            'gemini-2.5-flash',
                            tools=self._get_function_declarations()
                        )
                        print("✅ Google Gemini API được kích hoạt từ environment variable với Function Calling")
                    except Exception as tool_error:
                        print(f"⚠️ Lỗi khi khởi tạo tools: {tool_error}")
                        # Fallback: khởi tạo model không có tools
                        self.gemini_model = genai.GenerativeModel('gemini-2.5-flash')
                        print("✅ Google Gemini API được kích hoạt từ environment variable (không có Function Calling)")
                    
                    self.use_gemini = True
                except Exception as e:
                    print(f"⚠️ Không thể kích hoạt Gemini API: {e}")
                    self.use_gemini = False
        
        # Load vector database
        self.load_vector_database()
    
    def _get_function_declarations(self):
        """Định nghĩa các function có thể được gọi bởi Gemini"""
        import google.ai.generativelanguage as glm
        
        return [
            glm.Tool(
                function_declarations=[
                    glm.FunctionDeclaration(
                        name="check_inventory",
                        description="Kiểm tra số lượng tồn kho của sách theo tên. Sử dụng khi người dùng hỏi về số lượng, tồn kho, còn hàng hay không.",
                        parameters=glm.Schema(
                            type=glm.Type.OBJECT,
                            properties={
                                "book_title": glm.Schema(
                                    type=glm.Type.STRING,
                                    description="Tên sách cần kiểm tra tồn kho"
                                )
                            },
                            required=["book_title"]
                        )
                    ),
                    glm.FunctionDeclaration(
                        name="get_book_details",
                        description="Lấy thông tin chi tiết đầy đủ của một cuốn sách cụ thể, bao gồm giá, đánh giá, số trang, v.v.",
                        parameters=glm.Schema(
                            type=glm.Type.OBJECT,
                            properties={
                                "book_title": glm.Schema(
                                    type=glm.Type.STRING,
                                    description="Tên sách cần lấy thông tin chi tiết"
                                )
                            },
                            required=["book_title"]
                        )
                    )
                ]
            )
        ]
    
    def load_vector_database(self):
        """Load vector database đã tạo trước"""
        try:
            # Load FAISS index
            index_path = os.path.join(self.vector_db_path, "books_index.faiss")
            self.index = faiss.read_index(index_path)
            
            # Load books DataFrame (chứa toàn bộ thông tin cần thiết)
            books_df_path = os.path.join(self.vector_db_path, "books_df.pkl")
            self.books_df = pd.read_pickle(books_df_path)
            
            # Load sentence transformer model (hardcode model name)
            self.model = SentenceTransformer('all-MiniLM-L6-v2')
            
            print(f"✅ Đã load vector database với {len(self.books_df)} cuốn sách")
            
        except Exception as e:
            print(f"❌ Lỗi khi load vector database: {e}")
            raise
    
    def search_books(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """Tìm kiếm sách dựa trên query"""
        if self.index is None:
            raise ValueError("Vector database chưa được load!")
        
        # Xử lý đặc biệt cho câu hỏi "tương tự"
        if "tương tự" in query.lower() or "giống" in query.lower():
            # Trích xuất tên sách được nhắc đến
            import re
            book_patterns = [
                r"tương tự.*?([A-Za-z\s\u00C0-\u024F\u1E00-\u1EFF]+)",
                r"giống.*?([A-Za-z\s\u00C0-\u024F\u1E00-\u1EFF]+)",
                r"như.*?([A-Za-z\s\u00C0-\u024F\u1E00-\u1EFF]+)"
            ]
            
            mentioned_book = None
            for pattern in book_patterns:
                match = re.search(pattern, query, re.IGNORECASE)
                if match:
                    mentioned_book = match.group(1).strip()
                    break
            
            if mentioned_book:
                # Tìm sách được nhắc đến trong database
                book_matches = self.books_df[
                    self.books_df['title'].str.contains(mentioned_book, case=False, na=False)
                ]
                
                if not book_matches.empty:
                    reference_book = book_matches.iloc[0]
                    category = reference_book['category']
                    authors = reference_book['authors']
                    
                    # Tìm sách cùng thể loại hoặc tác giả, loại trừ sách gốc
                    similar_books = self.books_df[
                        ((self.books_df['category'] == category) | 
                         (self.books_df['authors'] == authors)) &
                        (self.books_df['title'] != reference_book['title'])
                    ].head(k)
                    
                    results = []
                    for idx, book in similar_books.iterrows():
                        book_dict = book.to_dict()
                        book_dict['similarity_score'] = 0.9  # High similarity for same category
                        book_dict['rank'] = len(results) + 1
                        results.append(book_dict)
                    
                    if results:
                        return results
        
        # Tìm kiếm thông thường
        query_embedding = self.model.encode([query])
        faiss.normalize_L2(query_embedding)
        
        # Tìm kiếm
        scores, indices = self.index.search(query_embedding.astype('float32'), k)
        
        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < len(self.books_df):
                book = self.books_df.iloc[idx].to_dict()
                book['similarity_score'] = float(score)
                book['rank'] = i + 1
                results.append(book)
        
        return results
    
    def check_inventory(self, book_title: str) -> Dict[str, Any]:
        """
        Function calling: Kiểm tra số lượng tồn kho của sách theo tên
        
        Args:
            book_title: Tên sách cần kiểm tra
            
        Returns:
            Dict chứa thông tin tồn kho
        """
        try:
            # Tìm sách trong database - sửa lỗi regex warning
            matching_books = self.books_df[
                self.books_df['title'].str.contains(book_title, case=False, na=False, regex=False)
            ]
            
            # Nếu không tìm thấy, thử tìm từ khóa chính
            if matching_books.empty:
                # Tách từ khóa chính từ tên sách
                keywords = book_title.lower().split()
                for keyword in keywords:
                    if len(keyword) > 2:  # Chỉ tìm từ có ít nhất 3 ký tự
                        keyword_matches = self.books_df[
                            self.books_df['title'].str.contains(keyword, case=False, na=False, regex=False)
                        ]
                        if not keyword_matches.empty:
                            matching_books = keyword_matches
                            print(f"🔍 Tìm thấy sách với từ khóa: {keyword}")
                            break
            
            if matching_books.empty:
                return {
                    "status": "not_found",
                    "message": f"Không tìm thấy sách với tên '{book_title}'",
                    "books": []
                }
            
            inventory_info = []
            for _, book in matching_books.iterrows():
                book_info = {
                    "title": book['title'],
                    "author": book['authors'],
                    "quantity": int(book['quantity']),
                    "price_usd": float(book['current_price']),
                    "price_vnd": int(book['current_price'] * 24000),
                    "rating": float(book['avg_rating']),
                    "reviews": int(book['n_review']),
                    "category": book['category'],
                    "pages": int(book['pages']),
                    "publisher": book['manufacturer'],
                    "cover_link": book.get('cover_link', ''),
                    "description": book.get('description', ''),
                    "status": "in_stock" if book['quantity'] > 0 else "out_of_stock"
                }
                inventory_info.append(book_info)
            
            return {
                "status": "found",
                "message": f"Tìm thấy {len(inventory_info)} cuốn sách phù hợp",
                "books": inventory_info
            }
            
        except Exception as e:
            return {
                "status": "error",
                "message": f"Lỗi khi kiểm tra tồn kho: {str(e)}",
                "books": []
            }
    
    def get_book_details(self, book_title: str) -> Dict[str, Any]:
        """
        Function calling: Lấy thông tin chi tiết của sách
        
        Args:
            book_title: Tên sách
            
        Returns:
            Dict chứa thông tin chi tiết
        """
        try:
            # Tìm sách chính xác nhất
            exact_match = self.books_df[
                self.books_df['title'].str.lower() == book_title.lower()
            ]
            
            if not exact_match.empty:
                book = exact_match.iloc[0]
            else:
                # Tìm tương tự - sửa lỗi regex warning
                similar_books = self.books_df[
                    self.books_df['title'].str.contains(book_title, case=False, na=False, regex=False)
                ]
                
                # Nếu không tìm thấy, thử tìm từ khóa chính
                if similar_books.empty:
                    keywords = book_title.lower().split()
                    for keyword in keywords:
                        if len(keyword) > 2:
                            keyword_matches = self.books_df[
                                self.books_df['title'].str.contains(keyword, case=False, na=False, regex=False)
                            ]
                            if not keyword_matches.empty:
                                similar_books = keyword_matches
                                print(f"🔍 Tìm thấy sách với từ khóa: {keyword}")
                                break
                
                if similar_books.empty:
                    return {"status": "not_found", "message": f"Không tìm thấy sách '{book_title}'"}
                book = similar_books.iloc[0]
            
            discount_percent = int(book['discount'] * 100) if not pd.isna(book['discount']) else 0
            
            return {
                "status": "found",
                "book_info": {
                    "title": book['title'],
                    "author": book['authors'],
                    "category": book['category'],
                    "pages": int(book['pages']),
                    "publisher": book['manufacturer'],
                    "quantity": int(book['quantity']),
                    "original_price_usd": float(book['original_price']),
                    "current_price_usd": float(book['current_price']),
                    "original_price_vnd": int(book['original_price'] * 24000),
                    "current_price_vnd": int(book['current_price'] * 24000),
                    "discount_percent": discount_percent,
                    "rating": float(book['avg_rating']),
                    "total_reviews": int(book['n_review']),
                    "stock_status": "Còn hàng" if book['quantity'] > 0 else "Hết hàng",
                    "cover_image": book.get('cover_link', 'N/A')
                }
            }
            
        except Exception as e:
            return {
                "status": "error", 
                "message": f"Lỗi khi lấy thông tin sách: {str(e)}"
            }
    
    def _prepare_context_for_llm(self, user_query: str, relevant_books: List[Dict[str, Any]]) -> str:
        """Chuẩn bị context cho LLM"""
        books_info = []
        for i, book in enumerate(relevant_books[:5], 1):
            # Chuyển đổi USD sang VND (tỷ giá khoảng 24,000)
            current_price_vnd = book['current_price'] * 24000
            original_price_vnd = book['original_price'] * 24000
            
            book_text = f"""
Sách {i}:
- Tên: {book['title']}
- Tác giả: {book['authors']}
- Thể loại: {book['category']}
- Giá hiện tại: {current_price_vnd:,.0f} VND
- Giá gốc: {original_price_vnd:,.0f} VND
- Đánh giá: {book['avg_rating']}/5.0 ({book['n_review']} reviews)
- Số trang: {book['pages']}
- Nhà xuất bản: {book['manufacturer']}
- Độ liên quan: {book['similarity_score']:.3f}
"""
            books_info.append(book_text)
        
        # Conversation history context
        history_context = ""
        if self.conversation_history:
            history_context = "\n\nLịch sử cuộc trò chuyện gần đây:\n"
            for i, (q, a) in enumerate(self.conversation_history[-3:], 1):  # Last 3 exchanges
                history_context += f"Q{i}: {q}\nA{i}: {a[:100]}...\n"
        
        context = f"""
Bạn là một AI assistant chuyên về sách và văn học, có kiến thức sâu rộng về các thể loại sách Việt Nam và quốc tế.

{history_context}

Người dùng hỏi: "{user_query}"

Dựa trên câu hỏi này, đây là những cuốn sách liên quan nhất từ cơ sở dữ liệu:

{"".join(books_info)}

Hướng dẫn trả lời:
1. NGẮN GỌN, ĐÚNG TRỌNG TÂM - không dài dòng
2. Nếu hỏi về giá/số lượng thì CHỈ nói giá VND/số lượng, KHÔNG dài dòng
3. Gợi ý sách: liệt kê tên + giá VND, tối đa 5 cuốn
4. KHÔNG dùng markdown syntax như **, -, *, #, [](), emoji/icon
5. Trả lời plain text đơn giản, dễ đọc
6. Với gợi ý sách: mô tả ngắn gọn ưu điểm của từng cuốn
7. Không dùng bullet points markdown, chỉ dùng số thứ tự hoặc dấu phẩy

Trả lời bằng tiếng Việt, plain text, ngắn gọn và đúng trọng tâm.
"""
        return context
    
    def _call_gemini_api(self, context: str, user_query: str) -> str:
        """Gọi Google Gemini API với Function Calling support"""
        try:
            # Tạo prompt với context
            full_prompt = f"""
{context}

QUAN TRỌNG: 
- Trả lời NGẮN GỌN, vừa phải
- Gợi ý sách: liệt kê tên + giá, mô tả ngắn ưu điểm
- Chỉ nói giá VND, không nhắc USD  
- KHÔNG dùng markdown syntax như **, -, *, #, bullet points, emoji/icon
- Chỉ dùng plain text, số thứ tự (1., 2., 3.) hoặc dấu phẩy ngăn cách
- Trả lời đầy đủ nhưng không dài dòng
- Nếu hỏi về số lượng/tồn kho, hãy gọi function check_inventory
- Nếu hỏi về thông tin chi tiết, hãy gọi function get_book_details

Câu hỏi: {user_query}
"""
            
            # Gọi Gemini với function calling enabled
            response = self.gemini_model.generate_content(full_prompt)
            
            # Kiểm tra nếu có function calls
            if response.candidates[0].content.parts:
                final_response = ""
                function_books_data = []  # Lưu books data từ function calling
                
                for part in response.candidates[0].content.parts:
                    if hasattr(part, 'function_call') and part.function_call:
                        # Xử lý function call
                        function_name = part.function_call.name
                        function_args = dict(part.function_call.args)
                        
                        print(f"🔧 Gemini gọi function: {function_name}")
                        print(f"📋 Arguments: {function_args}")
                        
                        # Gọi function tương ứng
                        if function_name == "check_inventory":
                            result = self.check_inventory(function_args.get("book_title", ""))
                        elif function_name == "get_book_details":
                            result = self.get_book_details(function_args.get("book_title", ""))
                        else:
                            result = {"status": "error", "message": "Unknown function"}
                        
                        print(f"📊 Kết quả function: {result['status']}")
                        
                        # Lưu books data từ function result
                        if result['status'] == 'found' and 'books' in result and result['books']:
                            # Chuyển đổi format cho nhất quán
                            for book in result['books']:
                                book_dict = {
                                    'title': book.get('title', ''),
                                    'authors': book.get('author', ''),
                                    'category': book.get('category', ''),
                                    'current_price': book.get('price_usd', 0),
                                    'original_price': book.get('price_usd', 0),
                                    'avg_rating': book.get('rating', 0),
                                    'n_review': book.get('reviews', 0),
                                    'pages': book.get('pages', 0),
                                    'manufacturer': book.get('publisher', ''),
                                    'quantity': book.get('quantity', 0),
                                    'cover_link': book.get('cover_link', ''),
                                    'description': book.get('description', ''),
                                    'similarity_score': 1.0  # Cao nhất vì là exact match
                                }
                                function_books_data.append(book_dict)
                        
                        # Tạo response từ kết quả function
                        function_response_prompt = f"""
Người dùng hỏi: "{user_query}"

Kết quả từ function {function_name}: {json.dumps(result, ensure_ascii=False, indent=2)}

Hãy tạo một response NGẮN GỌN bằng tiếng Việt từ kết quả này:
- Trả lời đúng câu hỏi, không dài dòng
- Chỉ nói giá VND nếu hỏi về giá
- KHÔNG dùng markdown syntax như **, -, *, #, emoji/icon
- Plain text đơn giản, dễ đọc
- Tối đa 50 từ
"""
                        
                        func_response = self.gemini_model.generate_content(function_response_prompt)
                        final_response += func_response.text.strip()
                        
                    elif hasattr(part, 'text') and part.text:
                        final_response += part.text
                
                return final_response.strip() if final_response else response.text.strip(), function_books_data
            
            return response.text.strip(), []
            
        except Exception as e:
            print(f"❌ Lỗi Gemini API: {e}")
            # Fallback: tự xử lý function calling nếu Gemini function calling bị lỗi
            fallback_response = self._fallback_function_calling(context, user_query)
            return fallback_response, []
    
    def _fallback_function_calling(self, context: str, user_query: str) -> str:
        """Fallback function calling khi Gemini function calling bị lỗi"""
        try:
            print("🔄 Fallback to manual function calling...")
            
            # Kiểm tra xem có cần gọi function không
            query_lower = user_query.lower()
            needs_inventory_check = any(keyword in query_lower for keyword in [
                'tồn kho', 'còn hàng', 'còn bao nhiêu', 'số lượng', 'kiểm tra', 'inventory',
                'còn không', 'hết hàng', 'available', 'còn', 'có bao nhiêu'
            ])
            
            needs_details = any(keyword in query_lower for keyword in [
                'thông tin chi tiết', 'chi tiết', 'details', 'thông tin đầy đủ'
            ])
            
            if needs_inventory_check or needs_details:
                # Trích xuất tên sách từ query
                book_title = self._extract_book_title_from_query(user_query)
                if book_title:
                    print(f"🔧 Fallback function call cho sách: {book_title}")
                    
                    if needs_inventory_check:
                        result = self.check_inventory(book_title)
                        print(f"📊 Kết quả check_inventory: {result['status']}")
                    else:
                        result = self.get_book_details(book_title)
                        print(f"📊 Kết quả get_book_details: {result['status']}")
                    
                    # Tạo response dựa trên kết quả function
                    if result['status'] == 'found' and 'books' in result:
                        books = result['books']
                        if books:
                            book = books[0]  # Lấy sách đầu tiên
                            if needs_inventory_check:
                                return f"Sách {book['title']} hiện có {book['quantity']} cuốn trong kho, giá {book['price_vnd']:,} VND."
                            else:
                                return f"Sách {book['title']} của {book['author']}, {book['pages']} trang, giá {book['price_vnd']:,} VND, đánh giá {book['rating']}/5.0."
                    elif result['status'] == 'found' and 'book_info' in result:
                        book = result['book_info']
                        if needs_inventory_check:
                            return f"Sách {book['title']} hiện có {book['quantity']} cuốn trong kho, giá {book['current_price_vnd']:,} VND."
                        else:
                            return f"Sách {book['title']} của {book['author']}, {book['pages']} trang, giá {book['current_price_vnd']:,} VND, đánh giá {book['rating']}/5.0."
                    else:
                        return f"Không tìm thấy thông tin về sách {book_title}."
            
            # Nếu không cần function call, dùng RAG bình thường  
            prompt = f"""
{context}

QUAN TRỌNG: 
- Trả lời NGẮN GỌN, vừa phải
- Gợi ý sách: liệt kê tên + giá, mô tả ngắn ưu điểm
- Chỉ nói giá VND, không nhắc USD  
- KHÔNG dùng markdown syntax như **, -, *, #, bullet points, emoji/icon
- Chỉ dùng plain text, số thứ tự (1., 2., 3.) hoặc dấu phẩy ngăn cách
- Trả lời đầy đủ nhưng không dài dòng

Câu hỏi: {user_query}

Trả lời:
"""
            
            # Tạo model đơn giản không có function calling để tránh lỗi
            import google.generativeai as genai
            simple_model = genai.GenerativeModel("gemini-2.5-flash-exp")
            response = simple_model.generate_content(prompt)
            return response.text.strip()
            
        except Exception as e:
            print(f"❌ Fallback cũng bị lỗi: {e}")
            return "Xin lỗi, có lỗi xảy ra khi xử lý câu hỏi của bạn."
    
    def _extract_book_title_from_query(self, user_query: str) -> str:
        """Trích xuất tên sách từ câu hỏi của user"""
        import re
        
        # Các trường hợp đặc biệt
        query_lower = user_query.lower()
        
        # Special case: Bạch Dạ Hành
        if 'bạch dạ hành' in query_lower or 'bach da hanh' in query_lower:
            return 'Bạch Dạ Hành'
        
        # Special case: Economix
        if 'economix' in query_lower:
            return 'Economix'
        
        # Special case: Súng Săn
        if 'súng săn' in query_lower or 'sung san' in query_lower:
            return 'Súng Săn'
        
        # Các pattern để tìm tên sách
        patterns = [
            r'sách\s+([^?!.,]+)',
            r'cuốn\s+([^?!.,]+)', 
            r'về\s+([^?!.,]+)',
            r'"([^"]+)"',
            r'\'([^\']+)\'',
            r'kiểm tra.*?([a-záàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờở]+(?:\s+[a-záàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờở]+)*)',
            r'tồn kho.*?([a-záàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờở]+(?:\s+[a-záàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờở]+)*)',
            r'còn.*?([a-záàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờở]+(?:\s+[a-záàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờở]+)*)',
            r'([a-záàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờở]+\s+[a-záàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờở]+)'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, user_query, re.IGNORECASE)
            if match:
                book_title = match.group(1).strip()
                # Làm sạch tên sách
                book_title = re.sub(r'\b(sách|cuốn|tồn kho|còn|hàng|không|bao nhiêu|số lượng)\b', '', book_title, flags=re.IGNORECASE).strip()
                if len(book_title) > 2:
                    return book_title
        
        # Backup: Loại bỏ stop words thủ công
        stop_words = [
            'kiểm tra', 'tồn kho', 'sách', 'cuốn', 'còn', 'hàng', 'không', 
            'bao nhiêu', 'số lượng', 'của', 'cho', 'tôi', 'về', 'thông tin', 
            'chi tiết', 'mình', 'có', 'để', 'và', 'hay', 'hoặc'
        ]
        
        words = user_query.split()
        filtered_words = []
        
        for word in words:
            word_clean = re.sub(r'[.,?!]', '', word).lower()
            if word_clean not in stop_words and len(word_clean) > 1:
                filtered_words.append(re.sub(r'[.,?!]', '', word))
        
        return ' '.join(filtered_words).strip()
    
    def _call_local_llm(self, context: str, user_query: str) -> str:
        """Fallback local LLM generation - DISABLED to avoid token length issues"""
        # Disable local LLM completely to avoid token length and indexing errors
        print("⚠️ Local LLM bị vô hiệu hóa để tránh lỗi token length")
        return self._generate_template_response(user_query, [])
    
    def _classify_user_intent(self, user_query: str) -> str:
        """Phân loại ý định của user query"""
        query_lower = user_query.lower()
        
        # Intent: Gợi ý nhiều sách
        suggestion_keywords = [
            'gợi ý', 'tương tự', 'giống', 'recommend', 'đề xuất', 
            'những cuốn', 'các cuốn', 'sách nào', 'top', 'best',
            'hay nhất', 'nổi tiếng', 'phổ biến', 'bestseller',
            'danh sách', 'list', 'nhiều', 'một số'
        ]
        
        for keyword in suggestion_keywords:
            if keyword in query_lower:
                return 'suggestion'
        
        # Intent: Hỏi về sách cụ thể (mặc định)
        return 'specific'
    
    def _extract_book_name_from_query(self, user_query: str) -> str:
        """Trích xuất tên sách từ câu hỏi một cách tổng quát bằng NLP"""
        import re
        
        # Danh sách stop words tiếng Việt
        stop_words = {
            'sách', 'cuốn', 'của', 'về', 'cho', 'tôi', 'mình', 'có', 'và', 'hay', 'hoặc',
            'bao', 'nhiêu', 'là', 'gì', 'còn', 'không', 'thông', 'tin', 'chi', 'tiết',
            'giá', 'tồn', 'kho', 'số', 'lượng', 'kiểm', 'tra', 'hỏi', 'muốn', 'cần',
            'được', 'rồi', 'này', 'đó', 'thì', 'mà', 'nào', 'nào', 'đâu', 'đây',
            'bạn', 'anh', 'chị', 'em', 'ạ', 'ơi', 'nhé', 'nha', 'hả', 'à', 'ư',
            'the', 'a', 'an', 'in', 'on', 'at', 'for', 'with', 'by', 'from', 'to',
            'sach', 'cuon', 'cua', 've', 'toi', 'minh', 'co', 'va', 'hoac', 'nhieu',
            'la', 'gi', 'con', 'khong', 'thong', 'tiet', 'gia', 'ton', 'luong'
        }
        
        # Bước 1: Làm sạch câu hỏi cơ bản
        query_clean = re.sub(r'[^\w\sÀ-ỹ]', ' ', user_query)
        query_clean = re.sub(r'\s+', ' ', query_clean).strip()
        
        # Bước 2: Tách từ và loại bỏ stop words
        words = query_clean.split()
        filtered_words = []
        
        for word in words:
            word_lower = word.lower()
            # Bỏ qua stop words và từ quá ngắn
            if word_lower not in stop_words and len(word) > 1:
                # Bỏ qua số thuần túy
                if not word.isdigit():
                    filtered_words.append(word)
        
        # Bước 3: Ghép lại thành tên sách candidate
        if not filtered_words:
            return ''
        
        book_name_candidate = ' '.join(filtered_words)
        
        # Bước 4: Tìm kiếm fuzzy trong database để xác nhận
        if len(book_name_candidate) > 2:
            # Thử tìm exact match trước
            exact_matches = self.books_df[
                self.books_df['title'].str.contains(book_name_candidate, case=False, na=False, regex=False)
            ]
            
            if not exact_matches.empty:
                # Tìm thấy exact match, trả về tên candidate
                return book_name_candidate
            
            # Thử từng từ riêng lẻ để tìm partial matches
            significant_words = [w for w in filtered_words if len(w) > 2]
            
            if significant_words:
                # Tìm cuốn sách có chứa nhiều từ khóa nhất
                best_match = None
                max_score = 0
                
                for _, book in self.books_df.iterrows():
                    book_title_lower = book['title'].lower()
                    score = 0
                    
                    for word in significant_words:
                        if word.lower() in book_title_lower:
                            score += 1
                    
                    # Bonus nếu từ đầu tiên khớp (thường là từ chính)
                    if significant_words[0].lower() in book_title_lower:
                        score += 0.5
                    
                    if score > max_score and score >= len(significant_words) * 0.5:  # Ít nhất 50% từ khớp
                        max_score = score
                        best_match = book
                
                if best_match is not None:
                    print(f"🎯 Auto-detected book: '{best_match['title']}' (score: {max_score}/{len(significant_words)})")
                    return book_name_candidate  # Trả về candidate gốc để search
        
        return ''
    
    def _sync_books_with_function_result(self, user_query: str, current_books: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Kiểm tra và đồng bộ books data với kết quả function calling"""
        try:
            # Chỉ sync khi có function calling cho câu hỏi về sách cụ thể
            query_lower = user_query.lower()
            needs_sync = any(keyword in query_lower for keyword in [
                'còn', 'con', 'tồn kho', 'ton kho', 'số lượng', 'so luong', 
                'giá', 'gia', 'bao nhiêu', 'bao nhieu', 'thông tin', 'thong tin'
            ])
            
            if not needs_sync:
                return current_books
            
            # Trích xuất tên sách từ query
            book_name = self._extract_book_name_from_query(user_query)
            if not book_name:
                return current_books
                
            print(f"🔄 Syncing books for: {book_name}")
            
            # Tìm sách chính xác trong database
            exact_matches = self.books_df[
                self.books_df['title'].str.contains(book_name, case=False, na=False, regex=False)
            ]
            
            if not exact_matches.empty:
                # Tìm thấy sách chính xác
                best_match = exact_matches.iloc[0]
                synced_book = {
                    **best_match.to_dict(),
                    'similarity_score': 1.0,
                    'rank': 1
                }
                print(f"✅ Synced to exact match: {best_match['title']}")
                return [synced_book]
            else:
                # Thử tìm kiếm không dấu
                book_name_no_accent = remove_accents(book_name)
                temp_df = self.books_df.copy()
                temp_df['title_no_accent'] = temp_df['title'].apply(remove_accents)
                
                accent_matches = temp_df[
                    temp_df['title_no_accent'].str.contains(book_name_no_accent, case=False, na=False, regex=False)
                ]
                
                if not accent_matches.empty:
                    best_match = accent_matches.iloc[0]
                    synced_book = {
                        **best_match.to_dict(),
                        'similarity_score': 0.9,
                        'rank': 1
                    }
                    print(f"✅ Synced to accent-insensitive match: {best_match['title']}")
                    return [synced_book]
            
            # Không tìm thấy, trả về current_books
            return current_books
            
        except Exception as e:
            print(f"⚠️ Sync error: {e}")
            return current_books
    
    def _generate_template_response(self, user_query: str, relevant_books: List[Dict[str, Any]]) -> str:
        """Template response khi LLM không hoạt động"""
        if not relevant_books:
            return "Không tìm thấy sách phù hợp. Thử từ khóa khác?"
        
        response = "Gợi ý sách:\n\n"
        
        for i, book in enumerate(relevant_books[:3], 1):
            # Chuyển đổi USD sang VND
            current_price_vnd = book['current_price'] * 24000
            response += f"{book['title']} ({current_price_vnd:,.0f} VND)\n"
        
        return response
    
    def chat(self, user_message: str, return_books: bool = False):
        """
        Xử lý tin nhắn từ user và trả về response
        
        Args:
            user_message: Tin nhắn từ user
            return_books: Có trả về thông tin sách không
            
        Returns:
            Response từ chatbot (str hoặc dict nếu return_books=True)
        """
        try:
            # Phân loại intent của user
            intent = self._classify_user_intent(user_message)
            
            # Tìm kiếm sách liên quan
            if intent == 'suggestion':
                # Trả về nhiều sách khi yêu cầu gợi ý
                relevant_books = self.search_books(user_message, k=5)
                num_books_to_return = 5
            else:
                # Cho câu hỏi cụ thể, thử trích xuất tên sách tự động
                book_name = self._extract_book_name_from_query(user_message)
                relevant_books = []
                
                if book_name:
                    print(f"🔍 Auto-extracted book name: '{book_name}'")
                    
                    # Tìm sách với scoring system để tìm match tốt nhất
                    best_matches = []
                    
                    # Tách từ khóa từ book_name để tìm kiếm linh hoạt
                    keywords = [w.strip() for w in book_name.split() if len(w.strip()) > 1]
                    
                    for _, book in self.books_df.iterrows():
                        book_title = book['title']
                        book_title_lower = book_title.lower()
                        book_title_no_accent = remove_accents(book_title)
                        
                        score = 0
                        total_keywords = len(keywords)
                        
                        for keyword in keywords:
                            keyword_lower = keyword.lower()
                            keyword_no_accent = remove_accents(keyword)
                            
                            # Exact match (có dấu)
                            if keyword_lower in book_title_lower:
                                score += 2.0
                            # No-accent match
                            elif keyword_no_accent in book_title_no_accent:
                                score += 1.5
                            # Partial match
                            elif any(k in book_title_lower for k in keyword_lower.split()):
                                score += 0.5
                        
                        # Bonus cho match ở đầu tiêu đề
                        if keywords and keywords[0].lower() in book_title_lower[:20]:
                            score += 1.0
                        
                        # Tính percentage match
                        match_percentage = score / (total_keywords * 2.0)  # Max score = 2.0 per keyword
                        
                        if match_percentage > 0.3:  # Ít nhất 30% keywords match
                            best_matches.append({
                                'book': book,
                                'score': score,
                                'match_percentage': match_percentage
                            })
                    
                    # Sắp xếp theo score giảm dần
                    best_matches.sort(key=lambda x: x['score'], reverse=True)
                    
                    if best_matches:
                        # Lấy cuốn sách có score cao nhất
                        best_book = best_matches[0]['book']
                        relevant_books = [{
                            **best_book.to_dict(),
                            'similarity_score': min(0.99, best_matches[0]['match_percentage']),
                            'rank': 1
                        }]
                        print(f"🎯 Found best match: '{best_book['title']}' (score: {best_matches[0]['score']:.1f}, match: {best_matches[0]['match_percentage']:.1%})")
                
                # Fallback: Vector search nếu không tìm thấy match tốt
                if not relevant_books:
                    print(f"⚠️ No good match found with auto-extraction, using vector search")
                    relevant_books = self.search_books(user_message, k=1)
                
                num_books_to_return = 1
            
            if not relevant_books:
                response_text = "Xin lỗi, tôi không tìm thấy sách nào phù hợp với yêu cầu của bạn. Bạn có thể thử với từ khóa khác không?"
                
                if return_books:
                    return {
                        "response": response_text,
                        "books": []
                    }
                return response_text
            else:
                # Chuẩn bị context
                context = self._prepare_context_for_llm(user_message, relevant_books)
                
                # Generate response - Ưu tiên Gemini API
                if self.use_gemini:
                    try:
                        response_text, function_books = self._call_gemini_api(context, user_message)
                        # Nếu có books từ function calling, dùng chúng thay vì relevant_books
                        if function_books:
                            relevant_books = function_books
                            print(f"🎯 Sử dụng {len(function_books)} sách từ function calling")
                    except Exception as e:
                        print(f"🔄 Gemini API lỗi: {e}")
                        print("🔄 Chuyển sang template response...")
                        response_text = self._generate_template_response(user_message, relevant_books)
                else:
                    # Không có Gemini API, sử dụng template response thay vì local LLM
                    print("ℹ️ Sử dụng template response do không có Gemini API")
                    response_text = self._generate_template_response(user_message, relevant_books)
            
            # Lưu vào conversation history
            self.conversation_history.append((user_message, response_text))
            
            # Giữ chỉ 10 exchanges gần nhất
            if len(self.conversation_history) > 10:
                self.conversation_history = self.conversation_history[-10:]
            
            # Trả về structured response nếu được yêu cầu
            if return_books:
                books_info = []
                for book in relevant_books[:num_books_to_return]:  # Trả về đúng số lượng theo intent
                    book_info = {
                        "title": book['title'],
                        "author": book['authors'], 
                        "category": book['category'],
                        "current_price_vnd": int(book['current_price'] * 24000),
                        "original_price_vnd": int(book['original_price'] * 24000),
                        "rating": float(book['avg_rating']),
                        "reviews": int(book['n_review']),
                        "pages": int(book['pages']),
                        "publisher": book['manufacturer'],
                        "quantity": int(book['quantity']),
                        "similarity_score": float(book['similarity_score']),
                        "cover_link": book.get('cover_link', ''),
                        "description": book.get('description', '')
                    }
                    books_info.append(book_info)
                
                return {
                    "response": response_text,
                    "books": books_info
                }
            
            return response_text
            
        except Exception as e:
            print(f"❌ Lỗi trong chat: {e}")
            error_response = "Xin lỗi, có lỗi xảy ra. Bạn có thể thử lại không?"
            
            if return_books:
                return {
                    "response": error_response,
                    "books": []
                }
            return error_response
    
    def chat_with_books(self, user_message: str):
        """
        Chat và trả về thông tin sách kèm theo
        
        Args:
            user_message: Tin nhắn từ user
            
        Returns:
            Dict chứa response và books info
        """
        return self.chat(user_message, return_books=True)


def main():
    """Test Enhanced RAG Chatbot"""
    # Khởi tạo chatbot (không dùng OpenAI API key trong demo)
    chatbot = EnhancedRAGChatbot()
    
    print("🤖 Enhanced RAG Chatbot đã sẵn sàng!")
    print("Hãy hỏi tôi về sách bạn quan tâm...\n")
    
    # Test queries
    test_queries = [
        "Gợi ý sách tiểu thuyết hay",
        "Tôi muốn đọc sách về tâm lý học",
        "Sách nào của Haruki Murakami có trong cửa hàng?",
        "Những cuốn sách kinh tế dưới 100k"
    ]
    
    for query in test_queries:
        print(f"👤 User: {query}")
        response = chatbot.chat(query)
        print(f"🤖 Bot: {response}")
        print("-" * 80)


if __name__ == "__main__":
    main()