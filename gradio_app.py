import gradio as gr
import joblib
import re
#النموذج و TF-IDF
model = joblib.load("fake_news_model.pkl")
print("model classes_:", model.classes_)
tfidf = joblib.load("tfidf_vectorizer.pkl")
# النص
def clean_text(text):
  text = str(text).lower()
  text = re.sub(r'[^a-zA-Z\s]', '', text)
  text = re.sub(r'\s+', ' ', text)
  return text.strip()
# بالخبر
def predict_news(news):
 if not news.strip():
  return "الرجاء إدخال خبر باللغة الإنجليزية."
 cleaned_news = clean_text(news)

 if not cleaned_news:
    return "الرجاء إدخال خبر صحيح."

 vectorized_news = tfidf.transform([cleaned_news])
 prediction = str(model.predict(vectorized_news)[0]).lower()

 if prediction == "fake":
    return "🚨 النتيجة: هذا الخبر مزيف (Fake News)"

 elif prediction == "real":
    return "✅ النتيجة: هذا الخبر حقيقي (Real News)"

 else:
    return "نتيجة النموذج: " + prediction
# Gradio
demo = gr.Interface(
fn=predict_news,
inputs=gr.Textbox(
lines=5,
label="أدخل الخبر باللغة الإنجليزية"
),
outputs=gr.Textbox(label="نتيجة التحليل"),
title="Fake News Detection",
description="نظام كشف الأخبار الحقيقية والمزيفة باستخدام الذكاء الاصطناعي"
)
demo.launch()