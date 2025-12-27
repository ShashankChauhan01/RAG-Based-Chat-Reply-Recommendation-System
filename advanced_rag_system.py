"""
Advanced RAG System with Generative Model
Combines retrieval with GPT-2 for contextual reply generation
"""

import pandas as pd
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import GPT2LMHeadModel, GPT2Tokenizer, AutoModelForCausalLM, AutoTokenizer
import faiss
from typing import List, Tuple, Dict
import pickle
import os
from collections import defaultdict

class AdvancedChatRAG:
    """
    Advanced RAG system that retrieves similar contexts and uses a generative model
    to create contextually appropriate replies.
    """
    
    def __init__(
        self,
        retriever_model: str = 'sentence-transformers/all-MiniLM-L6-v2',
        generator_model: str = 'gpt2',
        device: str = None
    ):
        """
        Initialize the advanced RAG system.
        
        Args:
            retriever_model: Model for encoding and retrieval
            generator_model: Model for reply generation
            device: Device to run models on (cuda/cpu)
        """
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Retrieval model
        print(f"Loading retriever: {retriever_model}")
        self.retriever = SentenceTransformer(retriever_model)
        self.embedding_dim = self.retriever.get_sentence_embedding_dimension()
        
        # Generation model
        print(f"Loading generator: {generator_model}")
        self.tokenizer = GPT2Tokenizer.from_pretrained(generator_model)
        self.generator = GPT2LMHeadModel.from_pretrained(generator_model)
        self.generator.to(self.device)
        
        # Set padding token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Storage
        self.conversations = []
        self.context_embeddings = None
        self.reply_texts = []
        self.context_texts = []
        self.index = None
        
    def load_and_prepare_data(self, file_path: str):
        """
        Load and prepare conversation data.
        """
        print(f"Loading data from {file_path}")
        df = pd.read_csv(file_path)
        
        # Group by conversation ID
        conversations_dict = defaultdict(list)
        for _, row in df.iterrows():
            conv_id = row['Conversation ID']
            conversations_dict[conv_id].append({
                'timestamp': row['Timestamp'],
                'sender': row['Sender'],
                'message': row['Message']
            })
        
        # Sort by timestamp
        for conv_id in conversations_dict:
            conversations_dict[conv_id].sort(key=lambda x: x['timestamp'])
        
        self.conversations = conversations_dict
        print(f"Loaded {len(self.conversations)} conversations")
        
        # Prepare context-reply pairs
        contexts = []
        replies = []
        
        for conv_id, messages in self.conversations.items():
            for i, msg in enumerate(messages):
                if msg['sender'] == 'User A' and i > 0:
                    # Build context
                    context_window = []
                    start_idx = max(0, i - 5)
                    
                    for j in range(start_idx, i):
                        prev_msg = messages[j]
                        context_window.append(f"{prev_msg['sender']}: {prev_msg['message']}")
                    
                    if context_window:
                        context_str = " | ".join(context_window)
                        contexts.append(context_str)
                        replies.append(msg['message'])
        
        self.context_texts = contexts
        self.reply_texts = replies
        print(f"Prepared {len(contexts)} training examples")
        
        return contexts, replies
    
    def build_retrieval_index(self):
        """
        Build FAISS index for retrieval.
        """
        print("Building retrieval index...")
        
        # Encode contexts
        embeddings = self.retriever.encode(
            self.context_texts,
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        self.context_embeddings = embeddings.astype('float32')
        
        # Build FAISS index
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        faiss.normalize_L2(self.context_embeddings)
        self.index.add(self.context_embeddings)
        
        print(f"Index built with {self.index.ntotal} vectors")
    
    def retrieve_top_k(self, query: str, k: int = 5) -> List[Tuple[str, str, float]]:
        """
        Retrieve top-k similar contexts and their replies.
        
        Returns:
            List of (context, reply, score) tuples
        """
        query_embedding = self.retriever.encode([query], convert_to_numpy=True).astype('float32')
        faiss.normalize_L2(query_embedding)
        
        similarities, indices = self.index.search(query_embedding, k)
        
        results = []
        for idx, sim in zip(indices[0], similarities[0]):
            if idx < len(self.context_texts):
                results.append((
                    self.context_texts[idx],
                    self.reply_texts[idx],
                    float(sim)
                ))
        
        return results
    
    def generate_reply(
        self,
        current_context: str,
        retrieved_examples: List[Tuple[str, str, float]],
        max_length: int = 50,
        temperature: float = 0.7,
        num_return_sequences: int = 1
    ) -> List[str]:
        """
        Generate replies using retrieved examples as context.
        
        Args:
            current_context: Current conversation context
            retrieved_examples: Retrieved similar contexts and replies
            max_length: Maximum length of generated text
            temperature: Sampling temperature
            num_return_sequences: Number of replies to generate
            
        Returns:
            List of generated replies
        """
        # Build prompt with retrieved examples
        prompt = "Generate a contextual reply based on similar conversations:\n\n"
        
        # Add top retrieved examples
        for i, (ctx, reply, score) in enumerate(retrieved_examples[:3], 1):
            prompt += f"Example {i}:\n"
            prompt += f"Context: {ctx}\n"
            prompt += f"Reply: {reply}\n\n"
        
        prompt += f"Current Context: {current_context}\n"
        prompt += "Reply:"
        
        # Tokenize
        inputs = self.tokenizer(prompt, return_tensors='pt', truncation=True, max_length=512)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Generate
        with torch.no_grad():
            outputs = self.generator.generate(
                **inputs,
                max_length=len(inputs['input_ids'][0]) + max_length,
                temperature=temperature,
                do_sample=True,
                top_k=50,
                top_p=0.95,
                num_return_sequences=num_return_sequences,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode and extract reply
        generated_replies = []
        for output in outputs:
            full_text = self.tokenizer.decode(output, skip_special_tokens=True)
            # Extract only the generated reply
            reply = full_text.split("Reply:")[-1].strip()
            # Clean up (remove extra context if present)
            reply = reply.split("\n")[0].strip()
            if reply:
                generated_replies.append(reply)
        
        return generated_replies
    
    def recommend_replies(
        self,
        current_conversation: List[Dict],
        num_recommendations: int = 3,
        use_generation: bool = True
    ) -> List[Dict]:
        """
        Get reply recommendations for current conversation.
        
        Args:
            current_conversation: Current conversation messages
            num_recommendations: Number of recommendations
            use_generation: Whether to generate new replies or just retrieve
            
        Returns:
            List of recommendation dictionaries with reply and metadata
        """
        # Build context
        context_window = []
        for msg in current_conversation[-5:]:
            context_window.append(f"{msg['sender']}: {msg['message']}")
        context_str = " | ".join(context_window)
        
        # Retrieve similar examples
        retrieved = self.retrieve_top_k(context_str, k=5)
        
        recommendations = []
        
        if use_generation:
            # Generate new replies
            generated = self.generate_reply(
                context_str,
                retrieved,
                num_return_sequences=num_recommendations
            )
            
            for i, reply in enumerate(generated):
                recommendations.append({
                    'reply': reply,
                    'type': 'generated',
                    'confidence': retrieved[0][2] if retrieved else 0.0,
                    'rank': i + 1
                })
        
        # Add top retrieved replies
        for i, (ctx, reply, score) in enumerate(retrieved[:num_recommendations]):
            recommendations.append({
                'reply': reply,
                'type': 'retrieved',
                'confidence': score,
                'rank': i + 1,
                'similar_context': ctx
            })
        
        return recommendations[:num_recommendations * 2]
    
    def save_model(self, save_dir: str = '/home/claude/advanced_rag_model'):
        """
        Save the RAG system.
        """
        os.makedirs(save_dir, exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, os.path.join(save_dir, 'faiss_index.bin'))
        
        # Save data
        with open(os.path.join(save_dir, 'rag_data.pkl'), 'wb') as f:
            pickle.dump({
                'context_texts': self.context_texts,
                'reply_texts': self.reply_texts,
                'context_embeddings': self.context_embeddings,
                'conversations': self.conversations
            }, f)
        
        print(f"Model saved to {save_dir}")


def main():
    """
    Main function to run the advanced RAG system.
    """
    print("="*80)
    print("Advanced RAG-Based Chat Reply Recommendation System")
    print("="*80)
    
    # Initialize system
    rag = AdvancedChatRAG(
        retriever_model='sentence-transformers/all-MiniLM-L6-v2',
        generator_model='gpt2'
    )
    
    # Load and prepare data
    data_path = '/mnt/user-data/uploads/conversationfile_xlsx_-_userAuserB.csv'
    rag.load_and_prepare_data(data_path)
    
    # Build retrieval index
    rag.build_retrieval_index()
    
    # Save model
    rag.save_model()
    
    print("\n" + "="*80)
    print("Testing Advanced RAG System")
    print("="*80)
    
    # Test conversation
    test_conversation = [
        {'sender': 'User B', 'message': 'Hey, how are you doing with the project?'},
        {'sender': 'User A', 'message': 'Making good progress on the design mockups.'},
        {'sender': 'User B', 'message': 'Great! Can you send them over by tomorrow?'}
    ]
    
    print("\nTest Conversation:")
    for msg in test_conversation:
        print(f"  {msg['sender']}: {msg['message']}")
    
    print("\n" + "-"*80)
    print("Recommendations for User A:")
    print("-"*80)
    
    recommendations = rag.recommend_replies(test_conversation, num_recommendations=3)
    
    print("\nGenerated Replies:")
    for i, rec in enumerate([r for r in recommendations if r['type'] == 'generated'], 1):
        print(f"\n{i}. {rec['reply']}")
        print(f"   [Confidence: {rec['confidence']:.4f}]")
    
    print("\n" + "-"*40)
    print("Retrieved Similar Replies:")
    print("-"*40)
    for i, rec in enumerate([r for r in recommendations if r['type'] == 'retrieved'], 1):
        print(f"\n{i}. {rec['reply']}")
        print(f"   [Similarity: {rec['confidence']:.4f}]")
    
    return rag


if __name__ == "__main__":
    rag = main()
