# Phi-3-mini Fine-Tuning Project

This project provides a complete setup for fine-tuning the Microsoft Phi-3-mini model on a custom dataset.

## Project Structure

- `fine_tune.py`: The main script for fine-tuning the model. It handles loading the pre-trained model, processing the dataset, and running the training loop.
- `requirements.txt`: A list of all the Python libraries required to run the project.
- `your_dataset.json`: A sample JSON file demonstrating the expected format for your custom dataset. Your data should be an array of JSON objects, each with "instruction", "input", and "output" fields.
- `load_model.py`: A utility script to verify that the environment is set up correctly by loading the Phi-3-mini model and tokenizer.

## Setup and Installation

Follow these steps to set up the environment and run the fine-tuning process on your GPU-enabled machine.

### 1. Create and Activate a Virtual Environment

It is highly recommended to use a virtual environment to manage project dependencies.

```bash
# Create a virtual environment with Python 3.10
python3.10 -m venv .venv

# Activate the virtual environment
source .venv/bin/activate
```

### 2. Install Dependencies

Install all the required libraries using the `requirements.txt` file.

```bash
pip install -r requirements.txt
```

### 3. Prepare Your Dataset

Replace the content of `your_dataset.json` with your own data. Ensure your dataset is a JSON array where each object contains "instruction", "input", and "output" fields, following the structure of the sample file.

### 4. Run the Fine-Tuning Script

Execute the `fine_tune.py` script to start the fine-tuning process. The script will load the pre-trained Phi-3-mini model, process your dataset, and save the fine-tuned model to the `./phi3_finetuned_model` directory.

```bash
python fine_tune.py
```

### 5. Verify the Setup (Optional)

You can run the `load_model.py` script to confirm that your environment is correctly configured and that the necessary libraries can load the model without issues.

```bash
python load_model.py
```

This will download and initialize the Phi-3-mini model and tokenizer, printing a success message if everything is set up correctly.
