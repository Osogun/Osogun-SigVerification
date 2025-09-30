import { useEffect, useState } from 'react';
import React from 'react';
import './RaportTab.css';
import NumberSlider from './NumberSilder';

const serverUrl = 'http://127.0.0.1:8000';

const RaportTab = () => {
    // stany komponentu
    const [availableModels, setAvailableModels] = useState([]);
    const [modelTab, setModelTab] = useState('');
    const [leftFile, setLeftFile] = useState(null);
    const [rightFile, setRightFile] = useState(null);
    const [leftImg, setLeftImg] = useState(null);
    const [rightImg, setRightImg] = useState(null);
    const [option, setOption] = useState('');
    const [xaiMethod, setXaiMethod] = useState('');
    const [leftFeature, setLeftFeature] = useState(null);
    const [rightFeature, setRightFeature] = useState(null);
    const [similarityScore, setSimilarityScore] = useState(null);
    const [gradCamIntensity, setGradCamIntensity] = useState(100);
    const [cutGuidedBackprop, setCutGuidedBackprop] = useState(false);
    // stany na metryki
    const [accuracy, setAccuracy] = useState(null);
    const [F1Score, setF1Score] = useState(null);
    const [precision, setPrecision] = useState(null);
    const [recall, setRecall] = useState(null);
    const [bestThreshold, setBestThreshold] = useState(null);
    const [backendReady, setBackendReady] = useState(false);    
    // stany na obrazy z backendu
    const [leftGradCamPositive, setLeftGradCamPositive] = useState(null);
    const [leftGradCamNegative, setLeftGradCamNegative] = useState(null);
    const [rightGradCamPositive, setRightGradCamPositive] = useState(null);
    const [rightGradCamNegative, setRightGradCamNegative] = useState(null);
    const [leftGuidedBackprop, setLeftGuidedBackprop] = useState(null);
    const [rightGuidedBackprop, setRightGuidedBackprop] = useState(null);
    const [leftGuidedGradCamPositive, setLeftGuidedGradCamPositive] = useState(null);
    const [leftGuidedGradCamNegative, setLeftGuidedGradCamNegative] = useState(null);
    const [rightGuidedGradCamPositive, setRightGuidedGradCamPositive] = useState(null);
    const [rightGuidedGradCamNegative, setRightGuidedGradCamNegative] = useState(null);
    const [leftGray, setLeftGray] = useState(null);
    const [rightGray, setRightGray] = useState(null);
    const [leftEdges, setLeftEdges] = useState(null);
    const [rightEdges, setRightEdges] = useState(null);
    const [leftMag, setLeftMag] = useState(null);
    const [rightMag, setRightMag] = useState(null);
    const [leftOrient, setLeftOrient] = useState(null);
    const [rightOrient, setRightOrient] = useState(null);
    const [leftHog, setLeftHog] = useState(null);
    const [rightHog, setRightHog] = useState(null);
    const [leftFft, setLeftFft] = useState(null);
    const [rightFft, setRightFft] = useState(null);

    // załadowanie dostępnych modeli z backendu przy montowaniu komponentu
    useEffect(() => {
        const loadModels = async () => {
            try {
                // spróbuj kilka razy, jeśli backend dopiero wstaje
                for (let i = 0; i < 10; i++) {
                    try {
                        const response = await fetch(`${serverUrl}/models`);
                        if (response.ok) {
                            const data = await response.json();
                            console.log("Odebrane modele:", data);
                            setBackendReady(true);
                            setAvailableModels(data.availableModels || data);
                            return;
                        }
                    } catch (err) {
                        console.warn("Backend jeszcze nie gotowy, retry...");
                        await new Promise(r => setTimeout(r, 1000)); // czekaj 1s
                    }
                }
            } catch (error) {
                console.error("Błąd podczas pobierania modeli:", error);
            }
        };
        loadModels();
    }, []);

    // funkcje obsługujące zmiany plików
    const handleLeftFileChange = (file) => {
        if (file) {
            setLeftFile(file); // oryginalny plik, do konwersji na base64, dla API backendu
            setLeftImg(URL.createObjectURL(file)); // do podglądu w frontendzie
        }
    };
    const handleRightFileChange = (file) => {
        if (file) {
            setRightFile(file);
            setRightImg(URL.createObjectURL(file));
        }
    };
    // funkcja zmieniająca wyświetlaną feature
    const handleFeatureChange = (feature) => {
        setOption(feature);
        if (feature === "Gray") {
            setLeftFeature(leftGray);
            setRightFeature(rightGray);
        } else if (feature === "Edges") {
            setLeftFeature(leftEdges);
            setRightFeature(rightEdges);
        } else if (feature === "Magnitude") {
            setLeftFeature(leftMag);
            setRightFeature(rightMag);
        } else if (feature === "Orientation") {
            setLeftFeature(leftOrient);
            setRightFeature(rightOrient);
        } else if (feature === "HOG") {
            setLeftFeature(leftHog);
            setRightFeature(rightHog);
        } else if (feature === "FFT") {
            setLeftFeature(leftFft);
            setRightFeature(rightFft);
        } else if (feature === "Guided Backprop") {
            setLeftFeature(leftGuidedBackprop);
            setRightFeature(rightGuidedBackprop);
        }
    }

    // funkcja wywoływana po kliknięciu "Generate report"
    const handleGenerateReport = async () => {
        if (!modelTab || !leftFile || !rightFile) {
            alert("Please upload images and select model.");
            return;
        }

        const formData = new FormData();
        // FormData nie potrzebuje konwersji obrazów do base64, obsługuje pliki bezpośrednio
        // automatycznie dba o konwersje do multipart/form-data
        formData.append("model", modelTab);
        formData.append("left_img", leftFile);
        formData.append("right_img", rightFile);
        formData.append("grad_cam_intensity", gradCamIntensity);
        formData.append("cut_guided_backprop", cutGuidedBackprop);

        const response = await fetch(`${serverUrl}/predict`, {
            method: "POST",
            body: formData,
        });

        if (!response.ok) {
            throw new Error(`HTTP error! ${response.status}`);
        }

        const data = await response.json();

        console.log("Response from backend:", data);

        // ustawienie stanów
        setSimilarityScore(data.similarityScore);
        setAccuracy(data.accuracy);
        setF1Score(data.f1_score);
        setPrecision(data.precision);
        setRecall(data.recall);
        setBestThreshold(data.best_threshold);
        // set feature images
        setLeftGray(`data:image/png;base64,${data.grayLeft}`);
        setRightGray(`data:image/png;base64,${data.grayRight}`);
        setLeftEdges(`data:image/png;base64,${data.edgesLeft}`);
        setRightEdges(`data:image/png;base64,${data.edgesRight}`);
        setLeftMag(`data:image/png;base64,${data.magLeft}`);
        setRightMag(`data:image/png;base64,${data.magRight}`);
        setLeftOrient(`data:image/png;base64,${data.orientLeft}`);
        setRightOrient(`data:image/png;base64,${data.orientRight}`);
        setLeftHog(`data:image/png;base64,${data.hogLeft}`);
        setRightHog(`data:image/png;base64,${data.hogRight}`);
        setLeftFft(`data:image/png;base64,${data.fftLeft}`);
        setRightFft(`data:image/png;base64,${data.fftRight}`);
        // set XAI images
        setLeftGradCamPositive(`data:image/png;base64,${data.leftGradCamPos}`);
        setLeftGradCamNegative(`data:image/png;base64,${data.leftGradCamNeg}`);
        setRightGradCamPositive(`data:image/png;base64,${data.rightGradCamPos}`);
        setRightGradCamNegative(`data:image/png;base64,${data.rightGradCamNeg}`);
        setLeftGuidedBackprop(`data:image/png;base64,${data.leftGuidedBackprop}`);
        setRightGuidedBackprop(`data:image/png;base64,${data.rightGuidedBackprop}`);
        setLeftGuidedGradCamPositive(`data:image/png;base64,${data.leftGuidedGradCamPos}`);
        setLeftGuidedGradCamNegative(`data:image/png;base64,${data.leftGuidedGradCamNeg}`);
        setRightGuidedGradCamPositive(`data:image/png;base64,${data.rightGuidedGradCamPos}`);
        setRightGuidedGradCamNegative(`data:image/png;base64,${data.rightGuidedGradCamNeg}`);
        // ustawienie feature zgodnie z aktualnym wyborem
        if (option === "Gray") {
            setLeftFeature(`data:image/png;base64,${data.grayLeft}`);
            setRightFeature(`data:image/png;base64,${data.grayRight}`);
        } else if (option === "Edges") {
            setLeftFeature(`data:image/png;base64,${data.edgesLeft}`);
            setRightFeature(`data:image/png;base64,${data.edgesRight}`);
        } else if (option === "Magnitude") {
            setLeftFeature(`data:image/png;base64,${data.magLeft}`);
            setRightFeature(`data:image/png;base64,${data.magRight}`);
        } else if (option === "Orientation") {
            setLeftFeature(`data:image/png;base64,${data.orientLeft}`);
            setRightFeature(`data:image/png;base64,${data.orientRight}`);
        } else if (option === "HOG") {
            setLeftFeature(`data:image/png;base64,${data.hogLeft}`);
            setRightFeature(`data:image/png;base64,${data.hogRight}`);
        } else if (option === "FFT") {
            setLeftFeature(`data:image/png;base64,${data.fftLeft}`);
            setRightFeature(`data:image/png;base64,${data.fftRight}`);
        } else if (option === "Guided Backprop") {
            setLeftFeature(`data:image/png;base64,${data.leftGuidedBackprop}`);
            setRightFeature(`data:image/png;base64,${data.rightGuidedBackprop}`);
        }
    };
    // renderowanie opcji modeli
    const renderModelOptions = () => {
        return availableModels.map((model) => (
            <option key={model} value={model}>{model}</option>
        ));
    };

    const renderXAIImage = (type, side) => {
        if(type===0 && side==="left") {
            if (xaiMethod === "Grad-CAM") {
                return leftGradCamPositive;
            } else if (xaiMethod === "Guided Grad-CAM") {
                return leftGuidedGradCamPositive;
            }
        } else if(type===0 && side==="right") {
            if (xaiMethod === "Grad-CAM") {
                return rightGradCamPositive;
            } else if (xaiMethod === "Guided Grad-CAM") {
                return rightGuidedGradCamPositive;
            }
        } else if(type===1 && side==="left") {
            if (xaiMethod === "Grad-CAM") {
                return leftGradCamNegative;
            } else if (xaiMethod === "Guided Grad-CAM") {
                return leftGuidedGradCamNegative;
            }
        } else if(type==1 && side==="right") {
            if (xaiMethod === "Grad-CAM") {
                return rightGradCamNegative;
            } else if (xaiMethod === "Guided Grad-CAM") {
                return rightGuidedGradCamNegative;
            }
        }
    };

    // główny render
    return (
        <div className='RaportTab'>
            <div className='settings-tab'>
                <div className='select-input'>
                    <label htmlFor="model-select">Choose model:</label>
                    <select
                        id="model-select"
                        className='model-select'
                        onChange={(e) => setModelTab(e.target.value)}
                        value={modelTab}
                    >
                        <option value="">{backendReady ? "---Select a model---" : "Loading..."}</option>
                        {renderModelOptions()}
                    </select>
                </div>
                <div htmlFor='XAI-method' className='select-input'>
                    <label htmlFor="xai-method-select">XAI Method:</label>
                    <select
                        id="xai-method-select"
                        className='model-select'
                        onChange={(e) => setXaiMethod(e.target.value)}
                        value={xaiMethod}
                    >
                        <option value="">---Select XAI method---</option>
                        <option value="Grad-CAM">Grad-CAM</option>
                        <option value="Guided Grad-CAM">Guided Grad-CAM</option>
                    </select>
                </div>

                <div className='select-input'>
                    <label htmlFor="option-select">Feature:</label>
                    <select
                        id="option-select"
                        className='model-select'
                        onChange={(e) => handleFeatureChange(e.target.value)}
                        value={option}
                    >
                        <option value="">---Select feature---</option>
                        <option value="Gray">Gray</option>
                        <option value="Edges">Edges</option>
                        <option value="Magnitude">Magnitude</option>
                        <option value="Orientation">Orientation</option>
                        <option value="HOG">HOG</option>
                        <option value="FFT">FFT</option>
                        <option value="Guided Backprop">Guided Backprop</option>
                    </select>
                </div>
                <NumberSlider value={gradCamIntensity} onChange={setGradCamIntensity} />
                <label style={{ display: "block", margin: "10px 0" }}>
                    <input
                        type="checkbox"
                        checked={cutGuidedBackprop}
                        onChange={(e) => setCutGuidedBackprop(e.target.checked)}
                        style={{ marginRight: "8px" }}
                    />
                    {"Cut Guided Backpropagation"}
                </label>
                <input
                    type="file"
                    className='first-input'
                    onChange={(e) => handleLeftFileChange(e.target.files[0])}
                />

                <input
                    type="file"
                    className='second-input'
                    onChange={(e) => handleRightFileChange(e.target.files[0])}
                />

                <button className='generate-report' onClick={handleGenerateReport}>Generate report</button>
            </div>

            <div className='raport-content'>
                <div className='scores'>
                    {similarityScore ? <h3 className='value-box'>Similarity Score: {similarityScore}</h3> : <h3></h3>}
                    {bestThreshold ? <h3 className='value-box'>Best Threshold: {bestThreshold}</h3> : <h3></h3>}
                </div>
                <div className='grid-container'>
                    {Array.from({ length: 12 }).map((_, index) => (
                        <div key={index} className='grid-item'>

                            {index === 0 ? (
                                <div>Img</div>
                            ) : null}

                            {index === 1 ? (
                                <div>Grad-Cam</div>
                            ) : null}

                            {index === 2 ? (
                                <div>Grad-Cam - inverse</div>
                            ) : null}

                            {index === 3 ? (
                                option ? <div>{option}</div> : <div>Feature</div>
                            ) : null}

                            {/* 4. item (index === 3) → leftImg */}
                            {index === 4 && leftImg ? (
                                <img src={leftImg} alt="Left preview" className="grid-img" />
                            ) : null}

                            {index === 5 && xaiMethod ? (
                                <img src={renderXAIImage(0, "left")} alt="Left XAI - positive" className="grid-img" />
                            ) : null}

                            {index === 6 && xaiMethod ? (
                                <img src={renderXAIImage(1, "left")} alt="Left XAI - negative" className="grid-img" />
                            ) : null}

                            {index === 7 && leftFeature ? (
                                <img src={leftFeature} alt="Left XAI" className="grid-img" />
                            ) : null}

                            {/* 7. item (index === 6) → RightImg */}
                            {index === 8 && rightImg ? (
                                <img src={rightImg} alt="Right preview" className="grid-img" />
                            ) : null}

                            {index === 9 && xaiMethod ? (
                                <img src={renderXAIImage(0, "right")} alt="Right XAI - positive" className="grid-img" />
                            ) : null}

                            {index === 10 && xaiMethod ? (
                                <img src={renderXAIImage(1, "right")} alt="Right XAI - negative" className="grid-img" />
                            ) : null}

                            {index === 11 && rightFeature ? (
                                <img src={rightFeature} alt="Right XAI" className="grid-img" />
                            ) : null}

                        </div>
                    ))}
                </div>
                <div className='metrics'>
                    {accuracy !== null && <div className='value-box'>Accuracy: {accuracy}</div>}
                    {F1Score !== null && <div className='value-box'>F1 Score: {F1Score}</div>}
                    {precision !== null && <div className='value-box'>Precision: {precision}</div>}
                    {recall !== null && <div className='value-box'>Recall: {recall}</div>}
                </div>
            </div>
        </div>
    );
};

export default RaportTab;
