# Interactive Resume Agent

This project creates a personal AI assistant that can chat on your behalf with potential employers, clients, or anyone visiting your website, using your resume (CV) as its primary knowledge base. It leverages OpenAI's powerful language models (like GPT-4o-mini) and function-calling capabilities to provide a dynamic, interactive, and "human-like" experience.

## 🚀 Key Features

*   **AI Persona:** The assistant fully embodies your professional persona, answering questions based on the provided CV and personal information.
*   **Smart Tool Usage (Function Calling):**
    *   **Contact Information Capture:** It can collect and save the email addresses and notes of users who wish to get in touch with you.
    *   **Unknown Question Logging:** It logs any questions it cannot answer from the CV or its existing knowledge, providing valuable insights for future improvements.
*   **Real-time Notifications:** Instantly sends a notification to your mobile device via **Pushover** whenever a new contact request is made or an unanswerable question is asked.
*   **Web Interface:** Offers a simple and user-friendly chat interface powered by **Gradio**.
*   **Easy Customization:** You can personalize the assistant in seconds by simply adding your own CV (`.pdf`) and personal details.

## ⚙️ How It Works

The project's workflow is straightforward:

1.  **Data Loading:** The application starts by reading the `me/cv.pdf` file and loading its content as text.
2.  **System Prompt Engineering:** This text is embedded into a master "system prompt" sent to the OpenAI API. This prompt instructs the AI on how to behave, defines its persona (you), and provides it with the knowledge from your CV.
3.  **User Interaction:** A user sends a message through the Gradio web interface.
4.  **AI Response & Tool Decision:** The message is sent to the OpenAI API. The model either generates a response based on its knowledge or decides that the user's request requires one of the predefined tools (`record_user_details` or `record_unknown_question`).
5.  **Tool Execution & Notification:** If a tool is triggered, the corresponding Python function is executed. For example, if `record_user_details` is called, the information is sent to you as a notification via the `Pushover` API.
6.  **Final Response:** The result from the tool's execution is sent back to the model, which then generates a final, context-aware response to the user (e.g., "Thank you, I have recorded your details!").

## 🛠️ Tech Stack

*   **Language Model (LLM):** OpenAI GPT-4o-mini
*   **Web UI:** Gradio
*   **PDF Parsing:** PyPDF
*   **Notifications:** Pushover & Requests
*   **Secret Management:** python-dotenv

## Screenshots

![Interactive Resume Agent Demo](https://github.com/user-attachments/assets/388602c3-731e-4ab2-9432-bda409cd7f26)
![Interactive Resume Agent Demo](https://github.com/user-attachments/assets/0b8f0705-10aa-4ada-be02-0f75b6353ccb)
![Interactive Resume Agent Demo](https://github.com/user-attachments/assets/76089933-d509-45e9-be84-2d13b70c60b5)

## 🚀 Setup and Installation

Follow these steps to run the project on your local machine.

### 1. Clone the Repository


```bash
git clone https://github.com/YOUR_USERNAME/YOUR_PROJECT_NAME.git
cd YOUR_PROJECT_NAME
```


### 4. Configure Environment Variables

Create a file named `.env` in the project's root directory and fill it with your own API keys:

```env
OPENAI_API_KEY="sk-..."
PUSHOVER_USER="your_pushover_user_key"
PUSHOVER_TOKEN="your_pushover_api_token"
```

### 5. Personalize the Agent

1.  Replace the existing `cv.pdf` file with your own resume. Ensure the filename remains the same.
2.  In the `PersonalAgentResume.ipynb` (or your `.py` script), update the `name = "Emirhan Hasırcı"` line with your own name.


## 📄 License

This project is licensed under the MIT License. See the `LICENSE` file for details.
