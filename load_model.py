import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def main():
    """
    Loads the Phi-3-mini model and tokenizer to verify the environment setup.
    """
    try:
        print("Loading Phi-3-mini model and tokenizer...")
        
        # Specify the model name
        model_name = "microsoft/Phi-3-mini-4k-instruct"
        
        # Load the tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Load the model
        model = AutoModelForCausalLM.from_pretrained(model_name)
        
        print("\nModel and tokenizer loaded successfully!")
        print("Your environment is ready for fine-tuning.")
        
    except Exception as e:
        print(f"\nAn error occurred: {e}")
        print("Please check your internet connection and library installations.")

if __name__ == "__main__":
    main()
