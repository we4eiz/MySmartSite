import re

from flask import Flask, render_template, request
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

sentiment_analyzer = pipeline("sentiment-analysis", model="blanchefort/rubert-base-cased-sentiment")

#generator = pineline("text-generation", model="sberbank-ai/rugpt3medium_based_on_gpt2")

tokenizer = AutoTokenizer.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")
model = AutoModelForCausalLM.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")

app = Flask(__name__)
def generate_recommendation(mood):
   prompt = (f"Посоветуй один популярный фильм для человека, у которого {mood} настроение."
             f"Назови только фильм и кратко объясни почему.")
   inputs = tokenizer(prompt, return_tensors='pt')

   outputs = model.generate(
      **inputs,
      max_length=70,
      do_sample=True,
      top_p=0.9,
      temperature=0.9,
      num_return_sequences=1
   )
   text = tokenizer.decode(outputs[0], skip_special_tokens=True)
   return text[len(prompt):].strip()

def extract_film_title(generated_text: str) -> str:
   if not generated_text:
      return ""
   match = re.search(r"«([^»]{2,100})»", generated_text)
   if match:
      return match.group(1)
   return generated_text.strip().splitlines()[0][:80].strip()
@app.route('/', methods=['GET', 'POST'])
def index():
   recommendation = ''
   user_text = ''

   if request.method == 'POST':
      user_text = request.form['message']

      result = sentiment_analyzer(user_text)[0]
      label = result['label']

      if label == 'POSITIVE':
         mood = "У тебя отличное настроение!"
      elif label == 'NEGATIVE':
         mood = "Тебе грустно ("
      else:
         mood = "Нейтральное настроение"

      ai_text = extract_film_title(generate_recommendation(mood))
      recommendation = f"Настроение: {mood}<br>Рекомендация: {ai_text}"

   return render_template('index.html', user_text=user_text, recommendation=recommendation)


if __name__ == '__main__':
   app.run(debug=True)


