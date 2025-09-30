import { useState } from 'react';
import './App.css';
import RaportTab from './RaportTab';

function App() {

  return (
    <div className="App">
      <div className="App-header">
        <div className="App-logo">SigVerification</div>
        <div className="App-menu"></div>
        <div className="App-logo"></div>
      </div>
      <div className="App-body">
        <RaportTab />
      </div>
      <div className="App-footer">Copyright © Oskar Gumowski 2025</div>
    </div>
  );
}

export default App;
