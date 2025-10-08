# PersonaRAG
A goofy idea brought into real life by few !
*Details to be added later

### File explaination:

**_create_chunks.py_** :

Imports the chat.txt file which has been exported from Whatsapp. This creates a single .json file for each user (tag) used in the group chats, with their respective messages. The chunks currently defined is k=1, to make each message as a single chunk.

test.py can be runned in two parts:  

 **_python test.py -- build_** : 
  
  This imports this .json file and makes the vector embeddings for them. A seperate vector embedding for seperate user, to get the retrieval from personalized 
databases while online phase. 

 **_python test.py -- interactive_** : 
  
  This starts the querying part, the usage and all is understandable from the guidelines that will come in the terminal.
  
  
# Ongoing Work:
  1. _VARIABLE CHUNK SIZE ---> Hypothesis : To make all the consecutive messages of an user a single chunk for better context capture_
  2. _SHIFTING FROM LOCAL MODEL to OpenAI ---> Hypothesis : To build a comparison environment between ( PersonaRAG + strong huge LLM models) and (PersonaRAGA + fine tuned small LLM )_
  3. _FINE TUNE ---> Figuring out a way to automate the fine-tune process **without** manually labelling the exported chats and converting it to a QnA data_
