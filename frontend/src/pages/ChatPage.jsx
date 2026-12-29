import React, { useEffect, useState } from 'react';
import ChatWindow from '../components/ChatWindow';
import Sidebar from '../components/Sidebar';
import { fetchDocuments } from '../services/api';

const ChatPage = () => {
    const [docs, setDocs] = useState([]);
    const [passages, setPassages] = useState(null);

    useEffect(() => {
        const getDocs = async () => {
            try {
                const fetched = await fetchDocuments();
                if (fetched && fetched.documents) {
                    setDocs(fetched.documents);
                    setPassages(fetched.passages ?? null);
                }
            } catch (err) {
                console.error("Failed to fetch documents", err);
            }
        };
        getDocs();
    }, []);

    return (
        <div className="h-screen w-screen bg-white dark:bg-black font-sans flex overflow-hidden transition-colors">
            {/* Left Sidebar */}
            <div className="hidden md:block flex-shrink-0 z-20 shadow-lg">
                <Sidebar docs={docs} />
            </div>

            {/* Main Content Area (Chat + Sources) */}
            <div className="flex flex-1 p-0 md:p-4 lg:p-6 overflow-hidden bg-gray-50/50 dark:bg-gray-900/30">
                <div className="w-full h-full max-w-[1600px] mx-auto overflow-hidden">
                    <ChatWindow docs={docs} passages={passages} />
                </div>
            </div>
        </div>
    );
};

export default ChatPage;
