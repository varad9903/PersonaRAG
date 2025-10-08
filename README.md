# PersonaRAG
A goofy idea brought into real life by few OnePiece lovers!

### File explaination
-----

### Implementation:
The codebase has multiple supporting files explained in the above section. To run the code, make sure llama3 has been setup as a LOCAL LLM.

The file _main.py_ triggers the pipeline in the following step-wise manner:

**_python main.py --process_** : 
  
  This will process the .txt file obtained while exporting the Whatsapp chats and build the chunks.json required for further steps.

 **_python main.py -- build_** : 
  
  This imports the chunks.json file and makes the vector embeddings for them. A seperate vector embedding for seperate user will be created, to get the retrieval from personalized databases while online phase. 

 **_python main.py -- interactive_** : 
  
  This starts the querying part, the usage and all is understandable from the guidelines that will come in the terminal.
  
  
# Ongoing Work:

They are focused towards increasing the accuracy / impersonating capabilites of LLM merely via texts of a person.
  1. _VARIABLE CHUNK SIZE ---> Hypothesis : To make all the consecutive messages of an user a single chunk for better context capture_
  2. _SHIFTING FROM LOCAL MODEL to OpenAI ---> Hypothesis : To build a comparison environment between ( PersonaRAG + strong huge LLM models) and (PersonaRAGA + fine tuned small LLM )_
  3. _FINE TUNE ---> Figuring out a way to automate the fine-tune process **without** manually labelling the exported chats and converting it to a QnA data_


# dependencies : 

 1. pip install faiss-cpu
 2. pip install tqdm
 3. pip install -U sentence-transformers