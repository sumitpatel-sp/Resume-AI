import google.generativeai as genai

genai.configure(api_key="AIzaSyA4eJWr7y7OlKXoF-73Bs5k-ST4qtAbwfA")

for model in genai.list_models():
    if "generateContent" in model.supported_generation_methods:
        print(model.name)