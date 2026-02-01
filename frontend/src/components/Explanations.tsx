import React from 'react';

interface ExplanationsProps {
  explanations: any;
}

const Explanations: React.FC<ExplanationsProps> = ({ explanations }) => {
  if (!explanations) return null;
  
  const items = Array.isArray(explanations) 
    ? explanations 
    : Object.values(explanations);
  
  if (items.length === 0) return null;

  return (
    <div className="bg-white rounded-lg shadow-md p-6 mb-6">
      <h3 className="text-lg font-semibold text-gray-800 mb-4 flex items-center">
        <svg className="w-5 h-5 mr-2 text-blue-500" fill="currentColor" viewBox="0 0 20 20">
          <path fillRule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7-4a1 1 0 11-2 0 1 1 0 012 0zM9 9a1 1 0 000 2v3a1 1 0 001 1h1a1 1 0 100-2v-3a1 1 0 00-1-1H9z" clipRule="evenodd" />
        </svg>
        Why is the air quality like this?
      </h3>
      
      <div className="space-y-3">
        {items.map((explanation, index) => (
          <div key={index} className="flex items-start">
            <div className="flex-shrink-0 w-2 h-2 bg-blue-400 rounded-full mt-2 mr-3"></div>
            <p className="text-gray-700 text-sm leading-relaxed">{explanation}</p>
          </div>
        ))}
      </div>
    </div>
  );
};

export default Explanations;