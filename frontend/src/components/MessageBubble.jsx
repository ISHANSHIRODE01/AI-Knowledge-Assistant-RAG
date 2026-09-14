import React from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import CitationCard from './CitationCard';

const MessageBubble = ({ message }) => {
    const isUser = message.role === 'user';
    const hasCitations = message.citations && message.citations.length > 0;

    return (
        <div className={`flex w-full ${isUser ? 'justify-end' : 'justify-start'} mb-4`}>
            <div className={`max-w-[85%] sm:max-w-[80%] rounded-2xl p-5 ${isUser ? 'bg-[#3b82f6] text-white rounded-br-sm' : 'bg-white border border-gray-200 text-gray-800 rounded-bl-sm shadow-sm'}`}>

                {!isUser ? (
                    <div className="prose prose-sm md:prose-base max-w-none text-gray-700 prose-headings:text-gray-800 prose-a:text-indigo-600">
                        <ReactMarkdown remarkPlugins={[remarkGfm]}>
                            {message.content || '...'}
                        </ReactMarkdown>
                    </div>
                ) : (
                    <div className="whitespace-pre-wrap font-medium">{message.content}</div>
                )}

                {!isUser && hasCitations && (
                    <div className="mt-5 pt-4 border-t border-gray-100">
                        <div className="flex items-center text-xs font-semibold text-gray-400 uppercase tracking-widest mb-3">
                            <span className="mr-3">Sources</span>
                            <span className="flex-1 h-px bg-gray-100"></span>
                        </div>
                        <div className="grid grid-cols-1 md:grid-cols-2 gap-3 mt-2">
                            {message.citations.map((cit, idx) => (
                                <CitationCard key={idx} citation={cit} />
                            ))}
                        </div>
                    </div>
                )}
            </div>
        </div>
    );
};

export default MessageBubble;
