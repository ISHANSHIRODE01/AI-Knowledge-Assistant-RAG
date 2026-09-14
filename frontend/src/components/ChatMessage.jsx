import React from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { User, Sparkles } from 'lucide-react';

const ChatMessage = ({ message }) => {
    const isUser = message.role === 'user';

    return (
        <div className={`flex w-full ${isUser ? 'justify-end' : 'justify-start'} mb-6`}>
            <div className={`flex max-w-[95%] xl:max-w-[85%] ${isUser ? 'flex-row-reverse' : 'flex-row'}`}>
                {/* Avatar */}
                <div className={`flex-shrink-0 w-8 h-8 rounded-full flex items-center justify-center ${
                    isUser ? 'bg-indigo-600 ml-3' : 'bg-emerald-500 mr-3'
                } text-white shadow-sm mt-1`}>
                    {isUser ? <User className="w-5 h-5" /> : <Sparkles className="w-5 h-5" />}
                </div>

                {/* Bubble */}
                <div className={`p-4 rounded-2xl ${
                    isUser 
                        ? 'bg-indigo-600 text-white rounded-tr-sm' 
                        : 'bg-white dark:bg-gray-800 border border-gray-200 dark:border-gray-700 text-gray-800 dark:text-gray-200 rounded-tl-sm shadow-sm'
                }`}>
                    {!isUser ? (
                        <div className="prose prose-sm md:prose-base max-w-none dark:prose-invert prose-p:leading-relaxed prose-pre:bg-gray-50 dark:prose-pre:bg-gray-900 prose-pre:text-gray-800 dark:prose-pre:text-gray-200 prose-a:text-indigo-600 dark:prose-a:text-indigo-400 marker:text-gray-400 break-words">
                            <ReactMarkdown remarkPlugins={[remarkGfm]}>
                                {message.content || '...'}
                            </ReactMarkdown>
                        </div>
                    ) : (
                        <div className="whitespace-pre-wrap font-medium text-[15px]">{message.content}</div>
                    )}
                </div>
            </div>
        </div>
    );
};

export default ChatMessage;
