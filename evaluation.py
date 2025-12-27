"""
Evaluation Module for Chat Reply Recommendation System
Implements BLEU, ROUGE, and Perplexity metrics
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
from collections import Counter
import math
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer


class ChatEvaluator:
    """
    Comprehensive evaluation suite for chat reply systems.
    """
    
    def __init__(self, model_name: str = 'gpt2'):
        """
        Initialize evaluator with perplexity model.
        
        Args:
            model_name: Model to use for perplexity calculation
        """
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Load model for perplexity
        print(f"Loading perplexity model: {model_name}")
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        self.model = GPT2LMHeadModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        
        # ROUGE scorer
        self.rouge = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        
        # BLEU smoothing
        self.smoothing = SmoothingFunction()
    
    def calculate_bleu(
        self,
        reference: str,
        candidate: str,
        weights: Tuple[float, ...] = (0.25, 0.25, 0.25, 0.25)
    ) -> float:
        """
        Calculate BLEU score between reference and candidate.
        
        Args:
            reference: Reference (ground truth) text
            candidate: Candidate (generated) text
            weights: Weights for n-gram precision (1-gram to 4-gram)
            
        Returns:
            BLEU score (0-1)
        """
        reference_tokens = reference.lower().split()
        candidate_tokens = candidate.lower().split()
        
        # Use smoothing to handle zero n-gram matches
        score = sentence_bleu(
            [reference_tokens],
            candidate_tokens,
            weights=weights,
            smoothing_function=self.smoothing.method1
        )
        
        return score
    
    def calculate_rouge(self, reference: str, candidate: str) -> Dict[str, float]:
        """
        Calculate ROUGE scores.
        
        Args:
            reference: Reference text
            candidate: Candidate text
            
        Returns:
            Dictionary with ROUGE-1, ROUGE-2, ROUGE-L F1 scores
        """
        scores = self.rouge.score(reference, candidate)
        
        return {
            'rouge1': scores['rouge1'].fmeasure,
            'rouge2': scores['rouge2'].fmeasure,
            'rougeL': scores['rougeL'].fmeasure
        }
    
    def calculate_perplexity(self, text: str) -> float:
        """
        Calculate perplexity of generated text.
        Lower perplexity indicates more fluent text.
        
        Args:
            text: Text to evaluate
            
        Returns:
            Perplexity score
        """
        # Encode text
        encodings = self.tokenizer(text, return_tensors='pt')
        input_ids = encodings.input_ids.to(self.device)
        
        # Calculate loss
        with torch.no_grad():
            outputs = self.model(input_ids, labels=input_ids)
            loss = outputs.loss
        
        # Perplexity is exp(loss)
        perplexity = torch.exp(loss).item()
        
        return perplexity
    
    def evaluate_single(
        self,
        reference: str,
        candidate: str,
        include_perplexity: bool = True
    ) -> Dict[str, float]:
        """
        Comprehensive evaluation of a single prediction.
        
        Args:
            reference: Ground truth reply
            candidate: Generated/retrieved reply
            include_perplexity: Whether to calculate perplexity
            
        Returns:
            Dictionary of all metrics
        """
        metrics = {}
        
        # BLEU scores
        metrics['bleu'] = self.calculate_bleu(reference, candidate)
        metrics['bleu-1'] = self.calculate_bleu(reference, candidate, weights=(1, 0, 0, 0))
        metrics['bleu-2'] = self.calculate_bleu(reference, candidate, weights=(0.5, 0.5, 0, 0))
        metrics['bleu-4'] = self.calculate_bleu(reference, candidate, weights=(0.25, 0.25, 0.25, 0.25))
        
        # ROUGE scores
        rouge_scores = self.calculate_rouge(reference, candidate)
        metrics.update(rouge_scores)
        
        # Perplexity
        if include_perplexity:
            metrics['perplexity'] = self.calculate_perplexity(candidate)
        
        # Additional metrics
        metrics['exact_match'] = 1.0 if reference.strip().lower() == candidate.strip().lower() else 0.0
        metrics['length_ratio'] = len(candidate.split()) / max(len(reference.split()), 1)
        
        return metrics
    
    def evaluate_batch(
        self,
        references: List[str],
        candidates: List[str],
        include_perplexity: bool = True
    ) -> Dict[str, float]:
        """
        Evaluate a batch of predictions and return average metrics.
        
        Args:
            references: List of ground truth replies
            candidates: List of generated/retrieved replies
            include_perplexity: Whether to calculate perplexity
            
        Returns:
            Dictionary of averaged metrics
        """
        all_metrics = []
        
        for ref, cand in zip(references, candidates):
            metrics = self.evaluate_single(ref, cand, include_perplexity)
            all_metrics.append(metrics)
        
        # Average all metrics
        avg_metrics = {}
        for key in all_metrics[0].keys():
            avg_metrics[key] = np.mean([m[key] for m in all_metrics])
        
        # Add standard deviations
        for key in all_metrics[0].keys():
            avg_metrics[f'{key}_std'] = np.std([m[key] for m in all_metrics])
        
        return avg_metrics
    
    def evaluate_rag_system(
        self,
        rag_system,
        test_data: pd.DataFrame,
        k: int = 3
    ) -> Dict[str, any]:
        """
        Comprehensive evaluation of RAG system on test data.
        
        Args:
            rag_system: Trained RAG system instance
            test_data: Test dataset with conversations
            k: Number of recommendations to evaluate
            
        Returns:
            Evaluation results dictionary
        """
        print("Evaluating RAG system...")
        
        # Prepare test cases
        references = []
        candidates = []
        contexts = []
        
        conversations = {}
        for _, row in test_data.iterrows():
            conv_id = row['Conversation ID']
            if conv_id not in conversations:
                conversations[conv_id] = []
            conversations[conv_id].append({
                'sender': row['Sender'],
                'message': row['Message'],
                'timestamp': row['Timestamp']
            })
        
        # Sort by timestamp
        for conv_id in conversations:
            conversations[conv_id].sort(key=lambda x: x['timestamp'])
        
        # Generate test cases
        for conv_id, messages in conversations.items():
            for i, msg in enumerate(messages):
                if msg['sender'] == 'User A' and i > 0:
                    # Get context
                    test_conv = messages[:i]
                    
                    # Get recommendation
                    try:
                        recommendations = rag_system.recommend_reply(test_conv, k=k)
                        if recommendations:
                            top_reply = recommendations[0][0]  # Top recommendation
                            
                            references.append(msg['message'])
                            candidates.append(top_reply)
                            
                            context_str = " | ".join([f"{m['sender']}: {m['message']}" for m in test_conv[-3:]])
                            contexts.append(context_str)
                    except Exception as e:
                        print(f"Error processing conversation {conv_id}: {e}")
                        continue
        
        print(f"Evaluating {len(references)} predictions...")
        
        # Calculate metrics
        results = self.evaluate_batch(references, candidates, include_perplexity=True)
        
        # Add example predictions
        results['num_examples'] = len(references)
        results['examples'] = []
        
        for i in range(min(5, len(references))):
            results['examples'].append({
                'context': contexts[i],
                'reference': references[i],
                'prediction': candidates[i],
                'bleu': self.calculate_bleu(references[i], candidates[i]),
                'rouge1': self.calculate_rouge(references[i], candidates[i])['rouge1']
            })
        
        return results


def print_evaluation_results(results: Dict):
    """
    Pretty print evaluation results.
    """
    print("\n" + "="*80)
    print("EVALUATION RESULTS")
    print("="*80)
    
    print(f"\nNumber of Test Examples: {results['num_examples']}")
    
    print("\n" + "-"*80)
    print("BLEU SCORES")
    print("-"*80)
    print(f"  BLEU-1:  {results['bleu-1']:.4f} (±{results['bleu-1_std']:.4f})")
    print(f"  BLEU-2:  {results['bleu-2']:.4f} (±{results['bleu-2_std']:.4f})")
    print(f"  BLEU-4:  {results['bleu-4']:.4f} (±{results['bleu-4_std']:.4f})")
    print(f"  BLEU:    {results['bleu']:.4f} (±{results['bleu_std']:.4f})")
    
    print("\n" + "-"*80)
    print("ROUGE SCORES")
    print("-"*80)
    print(f"  ROUGE-1: {results['rouge1']:.4f} (±{results['rouge1_std']:.4f})")
    print(f"  ROUGE-2: {results['rouge2']:.4f} (±{results['rouge2_std']:.4f})")
    print(f"  ROUGE-L: {results['rougeL']:.4f} (±{results['rougeL_std']:.4f})")
    
    print("\n" + "-"*80)
    print("OTHER METRICS")
    print("-"*80)
    print(f"  Perplexity:    {results['perplexity']:.4f} (±{results['perplexity_std']:.4f})")
    print(f"  Exact Match:   {results['exact_match']:.4f}")
    print(f"  Length Ratio:  {results['length_ratio']:.4f} (±{results['length_ratio_std']:.4f})")
    
    print("\n" + "="*80)
    print("EXAMPLE PREDICTIONS")
    print("="*80)
    
    for i, example in enumerate(results['examples'], 1):
        print(f"\nExample {i}:")
        print(f"  Context:    {example['context'][:80]}...")
        print(f"  Reference:  {example['reference']}")
        print(f"  Prediction: {example['prediction']}")
        print(f"  BLEU: {example['bleu']:.4f} | ROUGE-1: {example['rouge1']:.4f}")
        print("-"*80)


def main():
    """
    Main evaluation function.
    """
    print("="*80)
    print("Chat Reply System Evaluation")
    print("="*80)
    
    # Import RAG system
    from chat_rag_system import ChatRAGSystem
    
    # Load test data
    test_data_path = '/mnt/user-data/uploads/conversationfile_xlsx_-_userAuserB.csv'
    test_data = pd.read_csv(test_data_path)
    
    # Initialize RAG system
    print("\nInitializing RAG system...")
    rag_system = ChatRAGSystem()
    
    try:
        # Try loading pre-trained model
        rag_system.load_model()
        print("Loaded pre-trained model")
    except:
        # Train new model
        print("Training new model...")
        rag_system.load_data(test_data_path)
        contexts, replies = rag_system.prepare_training_data()
        rag_system.build_index(contexts, replies)
        rag_system.save_model()
    
    # Initialize evaluator
    evaluator = ChatEvaluator()
    
    # Run evaluation
    results = evaluator.evaluate_rag_system(rag_system, test_data, k=3)
    
    # Print results
    print_evaluation_results(results)
    
    # Save results
    import json
    with open('/home/claude/evaluation_results.json', 'w') as f:
        # Convert numpy types to python types for JSON serialization
        json_results = {k: float(v) if isinstance(v, (np.floating, float)) else v 
                       for k, v in results.items() if k != 'examples'}
        json.dump(json_results, f, indent=2)
    
    print(f"\nResults saved to /home/claude/evaluation_results.json")


if __name__ == "__main__":
    main()
