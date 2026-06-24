A satellite photo goes in. A CNN shrinks it down and pulls out features. Those features get chopped into a list of small vectors ("tokens"). A transformer lets every token "look at" every other token to build context. One final number (or set of numbers) comes out — a class, or a box.

IN ONLINE :
python -m pip download -r requirements.txt -d packages --only-binary=:all:

IN OFFLINE :
python -m pip install --no-index --find-links=packages -r requirements.txt

















/////
A machine learning project is run in phases: Data & Architecture Verification, Training, and Evaluation/Inference.

Phase 1: Data & Architecture Verification (Run First)
These files can be run immediately to verify that the dataset loads correctly and that the model architecture is structurally sound before any time-consuming training starts.

src\backend\data\dataset.py
What it does: Tests the dataset loading pipeline. It prepares the data, loads a few sample batches, and prints out the tensor shapes of the satellite images and their bounding box targets.
src\backend\archi\model_summary.py
What it does: Instantiates your object detection model and prints out a summary of the model parameters (how big the model is) and its computational complexity.
src\backend\archi\naflex_vit.py
What it does: Contains a test block for your NAFlex Vision Transformer backbone. It verifies that the core feature generation works on dummy data.
src\backend\archi\archi_test.py
What it does: Runs thorough cross-boundary influence tests on your tiled architecture. This proves mathematically that the model handles image edges correctly without "leaking" gradient information across tiles.
(Optional Utilities: pdf_extractor.py and image_description.py can be used here if you need to extract new data from PDFs or generate statistics on your dataset folder. They require command-line arguments).

Phase 2: Training (Run Next)
Once data and architecture are verified, you train the model.

src\backend\training\train.py
What it does: This is the main training loop. It takes the prepared data, passes it through the model, calculates the loss, and updates the model weights over several epochs. It saves the resulting model checkpoint to your checkpoints directory.
Phase 3: Evaluation & Inference (Run Last)
After you have a trained model checkpoint, you evaluate its accuracy and use it to make new predictions.

src\backend\evaluation\test.py
What it does: Runs the trained model against a separate test/validation dataset and computes metrics (like Mean Average Precision) to evaluate how well it performs.
src\backend\inference\inference.py
What it does: Takes your trained model checkpoint and applies it to new, unlabeled satellite images to output final bounding box predictions.
How would you like to proceed?
I can start by running the Phase 1 verification scripts for you right now so we can see their respective outputs, or we can jump straight to running train.py if your data is ready!

(Note: We will need to use your local virtual environment venv\Scripts\python and set the PYTHONPATH correctly when running these so they can find each other's modules, which I can handle for you.)