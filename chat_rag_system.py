"""
RAG-Based Chat Reply Recommendation System
Using Sentence Transformers for embeddings and FAISS for efficient retrieval
"""

import pandas as pd
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
import faiss
from typing import List, Tuple, Dict
import pickle
import os
from collections import defaultdict

class ChatRAGSystem:
    """
    Retrieval-Augmented Generation system for chat reply recommendations.
    Uses semantic search to find similar conversation contexts and recommend replies.
    """
    
    def __init__(self, model_name: str = 'sentence-transformers/all-MiniLM-L6-v2'):
        """
        Initialize the RAG system with a sentence transformer model.
        
        Args:
            model_name: HuggingFace model name for sentence embeddings
        """
        print(f"Loading embedding model: {model_name}")
        self.embedding_model = SentenceTransformer(model_name)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
        
        # Storage for conversations and embeddings
        self.conversations = []
        self.context_embeddings = None
        self.reply_texts = []
        self.index = None
        
        print(f"Model loaded. Embedding dimension: {self.embedding_dim}")
    
    def load_data(self, file_path: str):
        """
        Load conversation data from CSV file.
        
        Args:
            file_path: Path to the CSV file containing conversations
        """
        print(f"Loading data from {file_path}")
        df = pd.read_csv(file_path)
        
        # Group messages by conversation ID
        conversations_dict = defaultdict(list)
        for _, row in df.iterrows():
            conv_id = row['Conversation ID']
            conversations_dict[conv_id].append({
                'timestamp': row['Timestamp'],
                'sender': row['Sender'],
                'message': row['Message']
            })
        
        # Sort messages by timestamp within each conversation
        for conv_id in conversations_dict:
            conversations_dict[conv_id].sort(key=lambda x: x['timestamp'])
        
        self.conversations = conversations_dict
        print(f"Loaded {len(self.conversations)} conversations")
        
        return df
    
    def prepare_training_data(self) -> Tuple[List[str], List[str]]:
        """
        Prepare context-reply pairs for training/indexing.
        For each User A reply, use User B's previous messages as context.
        
        Returns:
            Tuple of (contexts, replies)
        """
        contexts = []
        replies = []
        
        for conv_id, messages in self.conversations.items():
            # Build context window for User A's replies
            conversation_history = []
            
            for i, msg in enumerate(messages):
                if msg['sender'] == 'User A' and i > 0:
                    # Context: previous messages from User B and earlier User A messages
                    context_window = []
                    
                    # Look back at previous messages (up to last 5 for context)
                    start_idx = max(0, i - 5)
                    for j in range(start_idx, i):
                        prev_msg = messages[j]
                        context_window.append(f"{prev_msg['sender']}: {prev_msg['message']}")
                    
                    if context_window:  # Only add if there's context
                        context_str = " | ".join(context_window)
                        contexts.append(context_str)
                        replies.append(msg['message'])
        
        print(f"Prepared {len(contexts)} context-reply pairs")
        return contexts, replies
    
    def build_index(self, contexts: List[str], replies: List[str]):
        """
        Build FAISS index for efficient similarity search.
        
        Args:
            contexts: List of conversation contexts
            replies: Corresponding replies
        """
        print("Encoding contexts into embeddings...")
        
        # Encode all contexts
        context_embeddings = self.embedding_model.encode(
            contexts,
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        self.context_embeddings = context_embeddings.astype('float32')
        self.reply_texts = replies
        
        # Build FAISS index for fast similarity search
        print("Building FAISS index...")
        self.index = faiss.IndexFlatIP(self.embedding_dim)  # Inner product (cosine similarity)
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(self.context_embeddings)
        self.index.add(self.context_embeddings)
        
        print(f"Index built with {self.index.ntotal} vectors")
    
    def retrieve_similar_contexts(self, query_context: str, k: int = 5) -> List[Tuple[str, float]]:
        """
        Retrieve k most similar contexts from the index.
        
        Args:
            query_context: Current conversation context
            k: Number of similar contexts to retrieve
            
        Returns:
            List of (reply, similarity_score) tuples
        """
        # Encode query context
        query_embedding = self.embedding_model.encode(
            [query_context],
            convert_to_numpy=True
        ).astype('float32')
        
        # Normalize for cosine similarity
        faiss.normalize_L2(query_embedding)
        
        # Search index
        similarities, indices = self.index.search(query_embedding, k)
        
        # Retrieve corresponding replies
        results = []
        for idx, sim in zip(indices[0], similarities[0]):
            if idx < len(self.reply_texts):
                results.append((self.reply_texts[idx], float(sim)))
        
        return results
    
    def recommend_reply(self, current_conversation: List[Dict], k: int = 3) -> List[Tuple[str, float]]:
        """
        Recommend replies based on current conversation context.
        
        Args:
            current_conversation: List of message dictionaries
            k: Number of recommendations to return
            
        Returns:
            List of (recommended_reply, confidence_score) tuples
        """
        # Build context from current conversation
        context_window = []
        for msg in current_conversation[-5:]:  # Last 5 messages
            context_window.append(f"{msg['sender']}: {msg['message']}")
        
        context_str = " | ".join(context_window)
        
        # Retrieve similar contexts and their replies
        recommendations = self.retrieve_similar_contexts(context_str, k=k)
        
        return recommendations
    
    def save_model(self, save_dir: str = '/home/claude/rag_model'):
        """
        Save the trained model and index.
        
        Args:
            save_dir: Directory to save model artifacts
        """
        os.makedirs(save_dir, exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, os.path.join(save_dir, 'faiss_index.bin'))
        
        # Save reply texts and embeddings
        with open(os.path.join(save_dir, 'model_data.pkl'), 'wb') as f:
            pickle.dump({
                'reply_texts': self.reply_texts,
                'context_embeddings': self.context_embeddings,
                'conversations': self.conversations
            }, f)
        
        print(f"Model saved to {save_dir}")
    
    def load_model(self, save_dir: str = '/home/claude/rag_model'):
        """
        Load a previously trained model and index.
        
        Args:
            save_dir: Directory containing model artifacts
        """
        # Load FAISS index
        self.index = faiss.read_index(os.path.join(save_dir, 'faiss_index.bin'))
        
        # Load reply texts and embeddings
        with open(os.path.join(save_dir, 'model_data.pkl'), 'rb') as f:
            data = pickle.load(f)
            self.reply_texts = data['reply_texts']
            self.context_embeddings = data['context_embeddings']
            self.conversations = data['conversations']
        
        print(f"Model loaded from {save_dir}")


def main():
    """
    Main function to demonstrate the RAG system.
    """
    print("="*80)
    print("Chat Reply Recommendation System using RAG")
    print("="*80)
    
    # Initialize system
    rag_system = ChatRAGSystem(model_name='sentence-transformers/all-MiniLM-L6-v2')
    
    # Load data
    data_path = '/mnt/user-data/uploads/conversationfile_xlsx_-_userAuserB.csv'
    rag_system.load_data(data_path)
    
    # Prepare training data
    contexts, replies = rag_system.prepare_training_data()
    
    # Build index
    rag_system.build_index(contexts, replies)
    
    # Save model
    rag_system.save_model()
    
    print("\n" + "="*80)
    print("Testing Recommendation System")
    print("="*80)
    
    # Test with a sample conversation
    test_conversation = [
        {'sender': 'User B', 'message': 'Hey, did you see the latest project updates?'},
        {'sender': 'User A', 'message': 'Yes, I noticed some changes in the timeline.'},
        {'sender': 'User B', 'message': 'We need to adjust our deliverables accordingly.'}
    ]
    
    print("\nTest Conversation Context:")
    for msg in test_conversation:
        print(f"  {msg['sender']}: {msg['message']}")
    
    print("\nTop 3 Recommended Replies for User A:")
    recommendations = rag_system.recommend_reply(test_conversation, k=3)
    
    for i, (reply, score) in enumerate(recommendations, 1):
        print(f"\n{i}. [Confidence: {score:.4f}]")
        print(f"   Reply: {reply}")
    
    return rag_system


if __name__ == "__main__":
    rag_system = main()
