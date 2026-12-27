# Website ko Streamlit par live karo (bina VS Code khole)

Isse tumhari RAG website internet par aa jayegi. Laptop band ho ya VS Code
band ho, link kholte hi website chalegi — koi bhi woh link khol sakta hai.
Ye bilkul free hai.

## Step 1: Nayi files GitHub par dalo

1. Zip file kholo. Usmein ye files hain:
   - `src/llm_generator.py`
   - `requirements.txt`
   - `DEPLOY_STREAMLIT.md` (ye wali file)
2. Apna GitHub repo kholo:
   https://github.com/Aditi9623/RAG-Academic-Research-Assistant
3. **Add file → Upload files** par click karo.
4. Zip se nikli files drag karke dalo.
   - Dhyan do: `llm_generator.py` ko repo ke `src` folder ke andar dalna hai.
     Uske liye pehle repo mein `src` folder kholo, phir wahan
     **Add file → Upload files** karo.
   - `requirements.txt` aur `DEPLOY_STREAMLIT.md` seedha repo ke pehle
     page (root) par dalo.
5. Neeche **Commit changes** dabao. Purani files apne aap nayi se badal
   jayengi.

## Step 2: Streamlit par deploy karo

1. Ye website kholo: https://share.streamlit.io
2. **Sign in with GitHub** se apne GitHub account se login karo.
   (Password sirf wahi dalna hai, kisi ko bhejna nahi hai.)
3. **New app** (ya "Create app") par click karo.
4. Ye bharo:
   - Repository: `Aditi9623/RAG-Academic-Research-Assistant`
   - Branch: `main`
   - Main file path: `app.py`
5. **Deploy** dabao aur thoda intezaar karo. Pehli baar sab kuch install
   hone mein kuch minute lag sakte hain.
6. Ho jane par tumhe ek link milega, jaise
   `https://tumhara-app.streamlit.app` — yahi tumhari website hai.
   Ye link kisi ko bhi bhej sakti ho.

## Kuch zaroori baatein

- **Pehli baar khulne mein time lagega:** Website kuch der use na ho toh
  so jati hai. Phir kholne par 1–2 minute lag sakte hain, ghabrana mat.
- **Cloud par chhota model chalega:** Streamlit free par memory kam hoti
  hai, isliye website par Qwen ka chhota 0.5B model chalega. Jawab laptop
  wale bade 1.5B model se thode simple honge, lekin website har jagah
  khulegi. Laptop/college PC par bada model chalane ke liye app chalane se
  pehle ye set karo:
  - Windows: `set QWEN_MODEL=Qwen/Qwen2.5-1.5B-Instruct`
  - Mac/Linux: `export QWEN_MODEL=Qwen/Qwen2.5-1.5B-Instruct`
- **Upload ki gayi PDFs aur chat history permanent nahi hai:** Cloud par
  filein hamesha ke liye save nahi hoti. Website restart hone par upload
  ki gayi PDFs aur purani chats mit sakti hain. 10 demo papers website
  par hamesha rahenge.
- **Viva/demo ke liye:** Laptop se chalana ab bhi sabse pakka hai. Website
  link share karne aur bina laptop khole dikhane ke liye best hai.
- Agar deploy mein koi error aaye, toh error ka screenshot bhej dena,
  main theek karke dungi.
