import React, { useState, useRef, useEffect } from 'react';
import ChatMessage from './ChatMessage';
import InputBox from './InputBox';
import SourcePanel from './SourcePanel';
import { streamAPI } from '../services/api';

const examples = [
    'How do DPR and ColBERT represent passages differently?',
    'What does bidirectional pretraining mean in BERT?',
    'Where does RAG get knowledge outside its model weights?',
    'What does HumanEval measure?',
];

const ChatWindow = ({ docs, passages }) => {
    const [messages, setMessages] = useState([]);
    const [input, setInput] = useState('');
    const [isLoading, setIsLoading] = useState(false);
    const [isStreaming, setIsStreaming] = useState(false);
    const messagesEndRef = useRef(null);

    const scrollToBottom = () => {
        messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    };

    useEffect(() => {
        if (messages.length) scrollToBottom();
    }, [messages]);

    const sendQuestion = async (question) => {
        const userMsg = question.trim();
        if (!userMsg || isStreaming) return;
        setInput('');
        const responseIndex = messages.length + 1;
        setMessages(prev => [...prev, { role: 'user', content: userMsg },
            { role: 'assistant', content: '', citations: [] }]);
        setIsLoading(true);
        setIsStreaming(true);

        const historyForAPI = messages.slice(-4).map(({ role, content }) => ({ role, content }));
        const updateResponse = (update) => {
            setMessages(prev => prev.map((message, index) =>
                index === responseIndex ? { ...message, ...update(message) } : message
            ));
        };

        try {
            await streamAPI(
                userMsg,
                historyForAPI,
                ({ chunk, citations }) => {
                    setIsLoading(false);
                    updateResponse(message => ({
                        content: message.content + chunk,
                        citations: [...new Map([...message.citations, ...citations]
                            .map(citation => [citation.id, citation])).values()],
                    }));
                },
                ({ final, citations }) => updateResponse(() => ({ content: final, citations }))
            );
        } catch (error) {
            updateResponse(() => ({ content: error.message, citations: [] }));
        } finally {
            setIsLoading(false);
            setIsStreaming(false);
        }
    };

    const handleSend = (event) => {
        event.preventDefault();
        void sendQuestion(input);
    };

    const papers = docs.filter(doc => doc.pdf_url);
    const latestCitations = [...messages].reverse().find(message => message.role === 'assistant')?.citations || [];

    return (
        <div className="flex h-full bg-white dark:bg-gray-900 overflow-hidden transition-colors rounded-xl shadow-xl border border-gray-200 dark:border-gray-700">
            {/* Center Panel (Chat + Input Box) */}
            <div className="flex flex-col flex-1 min-w-0 relative">
                {/* Header */}
                <div className="bg-white dark:bg-gray-800 border-b border-gray-200 dark:border-gray-700 px-6 py-4 flex items-center justify-between shadow-xs z-10 transition-colors">
                    <h1 className="text-lg font-bold text-gray-800 dark:text-gray-100">AI Knowledge Assistant</h1>
                </div>

                {/* Chat Area */}
                <div className="flex-1 overflow-y-auto p-4 md:p-6 bg-gray-50/50 dark:bg-gray-900/50">
                    <div className="max-w-4xl mx-auto space-y-1">
                        {messages.length === 0 && (
                            <section aria-labelledby="welcome-heading" className="mx-auto max-w-2xl py-6 sm:py-10 text-gray-900 dark:text-gray-100">
                                <h2 id="welcome-heading" className="text-2xl sm:text-3xl font-bold">Explore AI research with sources</h2>
                                <p className="mt-3 leading-relaxed text-sm sm:text-base text-gray-600 dark:text-gray-300">
                                    This demo searches curated notes linked to eight arXiv papers. Ask about a concept, compare methods, or look up a result.
                                    Answers are based on those excerpts. If the notes don?t cover your question, the assistant will say so.
                                </p>

                                <h3 className="mt-7 mb-3 font-semibold">Try a question</h3>
                                <div className="grid gap-2 sm:grid-cols-2">
                                    {examples.map(question => (
                                        <button key={question} type="button" onClick={() => void sendQuestion(question)}
                                            className="rounded-lg border border-gray-300 dark:border-gray-600 bg-white dark:bg-gray-800 px-4 py-3 text-left text-sm hover:border-indigo-500 focus-visible:outline-indigo-500">
                                            {question}
                                        </button>
                                    ))}
                                </div>

                                <details className="mt-6 rounded-lg border border-gray-300 dark:border-gray-600 p-4 text-sm">
                                    <summary className="cursor-pointer font-semibold">What?s in the dataset?</summary>
                                    <p className="mt-3 leading-relaxed text-gray-600 dark:text-gray-300">
                                        The public showcase uses 19 passages: curated notes linked to eight arXiv papers and three short demo notes.
                                        Topics include Transformers, BERT, T5, dense retrieval, RAG, ColBERT, BEIR and HumanEval.
                                        The notes summarize selected findings and methods from those papers. The full PDFs are available separately.
                                    </p>
                                    {passages !== null && (
                                        <p className="mt-2 text-gray-600 dark:text-gray-300">
                                            Current index: {passages} passages across {docs.length} sources.
                                        </p>
                                    )}
                                    {papers.length > 0 && (
                                        <ul className="mt-3 space-y-2">
                                            {papers.map(paper => (
                                                <li key={paper.pdf_url}>
                                                    <a className="text-indigo-700 dark:text-indigo-300 underline"
                                                        href={paper.pdf_url} target="_blank" rel="noopener noreferrer">
                                                        {paper.title} (PDF)
                                                    </a>
                                                </li>
                                            ))}
                                        </ul>
                                    )}
                                </details>

                                <p className="mt-4 text-sm text-gray-600 dark:text-gray-300">
                                    Select a numbered citation to inspect the excerpt, then choose <strong>Open paper PDF</strong> to read the original.
                                </p>
                            </section>
                        )}
                        {messages.map((msg, idx) => (
                            <ChatMessage key={idx} message={msg} />
                        ))}
                        {isLoading && (
                            <div role="status" aria-label="Searching the indexed sources" className="flex items-center space-x-2 text-indigo-400 dark:text-indigo-500 p-4">
                                <div className="w-2.5 h-2.5 bg-indigo-500 rounded-full animate-bounce"></div>
                                <div className="w-2.5 h-2.5 bg-indigo-500 rounded-full animate-bounce" style={{ animationDelay: '0.2s' }}></div>
                                <div className="w-2.5 h-2.5 bg-indigo-500 rounded-full animate-bounce" style={{ animationDelay: '0.4s' }}></div>
                            </div>
                        )}
                        <div ref={messagesEndRef} className="h-4" />
                    </div>
                </div>

                <InputBox 
                    input={input} 
                    setInput={setInput} 
                    handleSend={handleSend} 
                    isStreaming={isStreaming} 
                />
            </div>

            {/* Right Panel (Sources) */}
            <div className="hidden lg:flex h-full border-l border-gray-200 dark:border-gray-700 bg-white dark:bg-gray-800 transition-colors relative">
                <SourcePanel citations={latestCitations} />
            </div>
        </div>
    );
};

export default ChatWindow;
