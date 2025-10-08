#!/usr/bin/env python3
"""
Improved Vector DB với model embedding tối ưu cho tiếng Việt
"""

import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import os
import json
from typing import List, Dict, Any

class ImprovedBookVectorDB:
    def __init__(self, data_path: str, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"):
        """
        Khởi tạo Improved BookVectorDB với model tối ưu cho tiếng Việt
        
        Args:
            data_path: Đường dẫn đến file CSV chứa dữ liệu sách
            model_name: Tên model embedding (mặc định dùng multilingual model)
        """
        self.data_path = data_path
        self.model_name = model_name
        print(f"🔄 Đang load model embedding: {model_name}")
        self.model = SentenceTransformer(model_name)
        print(f"✅ Model đã được load: dimension = {self.model.get_sentence_embedding_dimension()}")
        
        self.books_df = None
        self.index = None
        self.book_texts = []
        
    def load_data(self):
        """Load dữ liệu sách từ CSV"""
        print("🔄 Đang load dữ liệu sách...")
        self.books_df = pd.read_csv(self.data_path)
        print(f"✅ Đã load {len(self.books_df)} cuốn sách")
        
    def prepare_enhanced_texts(self):
        """Chuẩn bị text cải tiến cho embeddings với nhiều thông tin hơn"""
        print("🔄 Đang chuẩn bị enhanced text cho embeddings...")
        
        self.book_texts = []
        for _, row in self.books_df.iterrows():
            # Tạo text mô tả chi tiết và có cấu trúc
            text_parts = []
            
            # Thông tin chính
            text_parts.append(f"Tên sách: {row['title']}")
            text_parts.append(f"Tác giả: {row['authors']}")
            text_parts.append(f"Thể loại: {row['category']}")
            
            # Thông tin chi tiết
            text_parts.append(f"Nhà xuất bản: {row['manufacturer']}")
            text_parts.append(f"Số trang: {row['pages']} trang")
            
            # Đánh giá và phản hồi
            if row['avg_rating'] > 0:
                text_parts.append(f"Đánh giá: {row['avg_rating']}/5 sao từ {row['n_review']} người đọc")
            
            # Giá cả
            if row['current_price'] > 0:
                discount = (row['original_price'] - row['current_price']) / row['original_price'] * 100
                text_parts.append(f"Giá: {row['current_price']:,.0f}đ (giảm {discount:.0f}%)")
            
            # Mô tả ngữ cảnh dựa trên thể loại
            category_lower = row['category'].lower()
            if 'tiểu thuyết' in category_lower:
                text_parts.append("Đây là tác phẩm tiểu thuyết phù hợp cho người yêu thích văn học và câu chuyện hấp dẫn")
            elif 'kinh tế' in category_lower or 'tài chính' in category_lower:
                text_parts.append("Sách chuyên về kinh tế tài chính giúp phát triển tư duy đầu tư và kinh doanh")
            elif 'tâm lý' in category_lower:
                text_parts.append("Sách tâm lý học giúp hiểu về hành vi con người và phát triển bản thân")
            elif 'self-help' in category_lower or 'phát triển' in category_lower:
                text_parts.append("Sách self-help hỗ trợ phát triển kỹ năng sống và cải thiện bản thân")
            elif 'trinh thám' in category_lower or 'kinh dị' in category_lower:
                text_parts.append("Tác phẩm hồi hộp căng thẳng với cốt truyện bí ẩn và hấp dẫn")
            
            # Keywords cho search
            keywords = []
            title_words = row['title'].lower().split()
            author_words = row['authors'].lower().split()
            category_words = row['category'].lower().split()
            
            keywords.extend(title_words[:3])  # Top 3 words from title
            keywords.extend(author_words[:2])  # Top 2 words from author
            keywords.extend(category_words)
            
            text_parts.append(f"Từ khóa: {' '.join(set(keywords))}")
            
            # Combine all parts
            full_text = ". ".join(text_parts)
            self.book_texts.append(full_text)
        
        print(f"✅ Đã chuẩn bị {len(self.book_texts)} enhanced text descriptions")
    
    def create_embeddings(self):
        """Tạo embeddings với optimization"""
        print("🔄 Đang tạo embeddings...")
        
        # Tạo embeddings với batch processing và normalization
        embeddings = self.model.encode(
            self.book_texts, 
            show_progress_bar=True,
            batch_size=16,  # Smaller batch size for stability
            normalize_embeddings=True  # Normalize embeddings
        )
        
        print(f"✅ Đã tạo embeddings với kích thước: {embeddings.shape}")
        return embeddings
    
    def create_optimized_faiss_index(self, embeddings: np.ndarray):
        """Tạo FAISS index được tối ưu"""
        print("🔄 Đang tạo optimized FAISS index...")
        
        dimension = embeddings.shape[1]
        
        # Sử dụng IndexFlatIP cho exact search với cosine similarity
        self.index = faiss.IndexFlatIP(dimension)
        
        # Thêm embeddings (đã được normalize)
        self.index.add(embeddings.astype('float32'))
        
        print(f"✅ Đã tạo FAISS index với {self.index.ntotal} vectors")
    
    def save_improved_database(self, save_dir: str):
        """Lưu improved vector database"""
        os.makedirs(save_dir, exist_ok=True)
        
        # Lưu FAISS index
        faiss.write_index(self.index, os.path.join(save_dir, "improved_books_index.faiss"))
        
        # Lưu metadata với thông tin model
        metadata = {
            'books_data': self.books_df.to_dict('records'),
            'book_texts': self.book_texts,
            'model_name': self.model_name,
            'model_dimension': self.model.get_sentence_embedding_dimension(),
            'total_books': len(self.books_df),
            'version': 'improved_v1.0',
            'features': ['enhanced_text', 'multilingual_embeddings', 'optimized_search']
        }
        
        with open(os.path.join(save_dir, "improved_metadata.json"), 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        
        # Lưu DataFrame
        self.books_df.to_pickle(os.path.join(save_dir, "improved_books_df.pkl"))
        
        print(f"✅ Đã lưu improved vector database tại: {save_dir}")
    
    def enhanced_search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """Enhanced search với query preprocessing"""
        if self.index is None:
            raise ValueError("Index chưa được tạo!")
        
        # Preprocess query
        processed_query = self._preprocess_query(query)
        
        # Tạo embedding cho query
        query_embedding = self.model.encode([processed_query], normalize_embeddings=True)
        
        # Tìm kiếm
        scores, indices = self.index.search(query_embedding.astype('float32'), k)
        
        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < len(self.books_df):
                book = self.books_df.iloc[idx].to_dict()
                book['similarity_score'] = float(score)
                book['rank'] = i + 1
                book['query_match_explanation'] = self._explain_match(query, book)
                results.append(book)
        
        return results
    
    def _preprocess_query(self, query: str) -> str:
        """Preprocess query để cải thiện search"""
        # Thêm context cho query
        processed = f"Tìm sách: {query}. "
        
        # Thêm synonyms/related terms
        query_lower = query.lower()
        
        if any(word in query_lower for word in ['tiểu thuyết', 'truyện', 'novel']):
            processed += "Thể loại văn học tiểu thuyết. "
        
        if any(word in query_lower for word in ['tâm lý', 'psychology']):
            processed += "Sách về tâm lý học và hành vi con người. "
        
        if any(word in query_lower for word in ['kinh tế', 'tài chính', 'đầu tư', 'economic']):
            processed += "Sách kinh tế tài chính và đầu tư. "
        
        if any(word in query_lower for word in ['trinh thám', 'detective', 'mystery']):
            processed += "Thể loại trinh thám bí ẩn. "
        
        return processed
    
    def _explain_match(self, query: str, book: Dict[str, Any]) -> str:
        """Giải thích tại sao sách này match với query"""
        explanations = []
        
        query_lower = query.lower()
        title_lower = book['title'].lower()
        category_lower = book['category'].lower()
        author_lower = book['authors'].lower()
        
        # Check title match
        query_words = query_lower.split()
        title_words = title_lower.split()
        
        common_words = set(query_words) & set(title_words)
        if common_words:
            explanations.append(f"Tên sách chứa: {', '.join(common_words)}")
        
        # Check category match
        if any(word in category_lower for word in query_words):
            explanations.append(f"Thuộc thể loại: {book['category']}")
        
        # Check author match  
        if any(word in author_lower for word in query_words):
            explanations.append(f"Tác giả: {book['authors']}")
        
        return " | ".join(explanations) if explanations else "Semantic similarity"


def main():
    """Main function để tạo improved vector database"""
    print("🚀 Creating Improved Vector Database for Vietnamese Books\n")
    
    # Đường dẫn
    data_path = "../recommendation_system/data/books_prepared.csv"
    save_dir = "./improved_vector_db"
    
    # Test với model tốt cho tiếng Việt
    model_options = [
        "paraphrase-multilingual-MiniLM-L12-v2",  # Recommended
        # "sentence-transformers/LaBSE",  # Alternative (larger)
        # "all-MiniLM-L6-v2"  # Fallback (English-focused)
    ]
    
    for model_name in model_options:
        try:
            print(f"🔄 Testing model: {model_name}")
            
            # Tạo improved vector DB
            vector_db = ImprovedBookVectorDB(data_path, model_name)
            
            # Process với enhanced features
            vector_db.load_data()
            vector_db.prepare_enhanced_texts()
            embeddings = vector_db.create_embeddings()
            vector_db.create_optimized_faiss_index(embeddings)
            vector_db.save_improved_database(save_dir)
            
            # Test enhanced search
            print("\n=== Test Enhanced Search ===")
            test_queries = [
                "tiểu thuyết tình cảm hay",
                "sách tâm lý học thực hành", 
                "truyện trinh thám hấp dẫn",
                "sách Haruki Murakami"
            ]
            
            for query in test_queries:
                print(f"\n🔍 Query: {query}")
                results = vector_db.enhanced_search(query, k=2)
                for book in results:
                    print(f"  📚 {book['title']} - {book['authors']}")
                    print(f"      Score: {book['similarity_score']:.3f} | {book['query_match_explanation']}")
            
            print(f"\n✅ Improved vector database created successfully with {model_name}!")
            break  # Successful, no need to try other models
            
        except Exception as e:
            print(f"❌ Failed with {model_name}: {e}")
            continue


if __name__ == "__main__":
    main()