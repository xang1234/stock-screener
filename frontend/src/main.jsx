import React from 'react';
import ReactDOM from 'react-dom/client';
// vite.config.js resolves this to App.jsx, or to the lean static-site root
// when VITE_STATIC_SITE=true.
import App from '@app-entry';
import './index.css';

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
