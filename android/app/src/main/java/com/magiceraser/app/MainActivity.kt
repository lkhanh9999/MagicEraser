package com.magiceraser.app

import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.graphics.PointF
import android.graphics.RectF
import android.net.Uri
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AutoFixHigh
import androidx.compose.material.icons.rounded.Circle
import androidx.compose.material.icons.rounded.DeleteOutline
import androidx.compose.material.icons.rounded.Download
import androidx.compose.material.icons.rounded.FullscreenExit
import androidx.compose.material.icons.rounded.PhotoLibrary
import androidx.compose.material.icons.rounded.Redo
import androidx.compose.material.icons.rounded.Share
import androidx.compose.material.icons.rounded.Undo
import androidx.compose.material.icons.rounded.Visibility
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.FileProvider
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.util.UUID
import kotlin.math.max
import kotlin.math.roundToInt

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            val colors = darkColorScheme(
                primary = Color(0xFF2563EB),
                onPrimary = Color.White,
                background = Color(0xFF111318),
                surface = Color(0xFF181B22)
            )
            MaterialTheme(colorScheme = colors) {
                MagicEraserScreen()
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun MagicEraserScreen() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    val samDetector = remember { SamObjectDetector(context) }
    val inpainter = remember { InpainterEngine(context) }

    var originalBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var isSourcePng by remember { mutableStateOf(false) }
    val imageHistory = remember { mutableStateListOf<Bitmap>() }
    var historyIndex by remember { mutableIntStateOf(-1) }
    var currentImageToken by remember { mutableStateOf("") }
    val maxHistory = 5

    val strokes = remember { mutableStateListOf<EraseStroke>() }
    val redoStrokes = remember { mutableStateListOf<EraseStroke>() }
    val detectedMasks = remember { mutableStateListOf<DetectedObjectMask>() }
    val redoMasks = remember { mutableStateListOf<DetectedObjectMask>() }
    val undoStack = remember { mutableStateListOf<MaskEditType>() }
    val redoStack = remember { mutableStateListOf<MaskEditType>() }

    var selectedModel by remember { mutableStateOf(InpaintingModel.MIGAN) }
    var editorMode by remember { mutableStateOf(EditorMode.BRUSH) }
    var brushRatio by remember { mutableFloatStateOf(0.045f) }
    var zoomScale by remember { mutableFloatStateOf(1f) }
    var panOffset by remember { mutableStateOf(Offset.Zero) }
    var showOriginal by remember { mutableStateOf(false) }

    var isProcessing by remember { mutableStateOf(false) }
    var processingMessage by remember { mutableStateOf("") }
    var alertMessage by remember { mutableStateOf<String?>(null) }

    val activeImage = imageHistory.getOrNull(historyIndex)
    val hasAnyMask = strokes.isNotEmpty() || detectedMasks.isNotEmpty()
    val canUndo = undoStack.isNotEmpty() || historyIndex > 0
    val canRedo = redoStack.isNotEmpty() ||
        historyIndex < imageHistory.size - 1

    fun clearRedo() {
        redoStrokes.clear()
        redoMasks.clear()
        redoStack.clear()
    }

    fun clearAllSelections() {
        strokes.clear()
        detectedMasks.clear()
        undoStack.clear()
        clearRedo()
    }

    val photoPicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia()
    ) { uri: Uri? ->
        if (uri == null) return@rememberLauncherForActivityResult
        scope.launch {
            isProcessing = true
            processingMessage = "Đang tải ảnh..."
            try {
                val (bmp, isPng) = loadBitmapFromUri(context, uri)
                samDetector.invalidateCache()
                originalBitmap = bmp
                isSourcePng = isPng
                imageHistory.clear()
                imageHistory.add(bmp)
                historyIndex = 0
                currentImageToken = UUID.randomUUID().toString()
                clearAllSelections()
                zoomScale = 1f
                panOffset = Offset.Zero
                editorMode = EditorMode.BRUSH
                showOriginal = false
            } catch (e: Exception) {
                alertMessage = "Không thể đọc ảnh: ${e.localizedMessage}"
            } finally {
                isProcessing = false
            }
        }
    }

    fun launchPicker() {
        photoPicker.launch(
            PickVisualMediaRequest(
                ActivityResultContracts.PickVisualMedia.ImageOnly
            )
        )
    }

    fun undoAction() {
        if (undoStack.isNotEmpty()) {
            when (undoStack.removeAt(undoStack.lastIndex)) {
                MaskEditType.STROKE -> if (strokes.isNotEmpty()) {
                    redoStrokes.add(strokes.removeAt(strokes.lastIndex))
                    redoStack.add(MaskEditType.STROKE)
                }
                MaskEditType.OBJECT_MASK -> if (detectedMasks.isNotEmpty()) {
                    redoMasks.add(detectedMasks.removeAt(detectedMasks.lastIndex))
                    redoStack.add(MaskEditType.OBJECT_MASK)
                }
            }
        } else if (historyIndex > 0) {
            historyIndex--
            currentImageToken = UUID.randomUUID().toString()
        }
    }

    fun redoAction() {
        if (redoStack.isNotEmpty()) {
            when (redoStack.removeAt(redoStack.lastIndex)) {
                MaskEditType.STROKE -> if (redoStrokes.isNotEmpty()) {
                    strokes.add(redoStrokes.removeAt(redoStrokes.lastIndex))
                    undoStack.add(MaskEditType.STROKE)
                }
                MaskEditType.OBJECT_MASK -> if (redoMasks.isNotEmpty()) {
                    detectedMasks.add(redoMasks.removeAt(redoMasks.lastIndex))
                    undoStack.add(MaskEditType.OBJECT_MASK)
                }
            }
        } else if (historyIndex < imageHistory.size - 1) {
            historyIndex++
            currentImageToken = UUID.randomUUID().toString()
        }
    }

    fun detectAtPoint(normPoint: PointF) {
        val img = activeImage ?: return
        if (isProcessing) return
        val token = currentImageToken
        val sessionOrig = originalBitmap

        processingMessage = "Đang nhận diện vật thể..."
        isProcessing = true
        scope.launch {
            try {
                val mask = samDetector.detectPoint(img, token, normPoint)
                if (sessionOrig === originalBitmap &&
                    token == currentImageToken
                ) {
                    if (mask != null) {
                        detectedMasks.add(mask)
                        undoStack.add(MaskEditType.OBJECT_MASK)
                        clearRedo()
                    } else {
                        alertMessage = "Không tách được vật thể tại điểm này. " +
                            "Hãy thử khoanh tròn hoặc chuyển sang Tô nét."
                    }
                }
            } catch (e: Exception) {
                alertMessage = "Lỗi MobileSAM: ${e.localizedMessage}"
            } finally {
                isProcessing = false
            }
        }
    }

    fun detectInBox(normBox: RectF) {
        val img = activeImage ?: return
        if (isProcessing) return
        val token = currentImageToken
        val sessionOrig = originalBitmap

        processingMessage = "Đang khoanh vùng vật thể..."
        isProcessing = true
        scope.launch {
            try {
                val mask = samDetector.detectBox(img, token, normBox)
                if (sessionOrig === originalBitmap &&
                    token == currentImageToken
                ) {
                    if (mask != null) {
                        detectedMasks.add(mask)
                        undoStack.add(MaskEditType.OBJECT_MASK)
                        clearRedo()
                    } else {
                        alertMessage = "Không tách được vật thể trong vùng " +
                            "khoanh. Hãy khoanh gọn lại hoặc Tô nét."
                    }
                }
            } catch (e: Exception) {
                alertMessage = "Lỗi MobileSAM: ${e.localizedMessage}"
            } finally {
                isProcessing = false
            }
        }
    }

    fun runErase() {
        val img = activeImage ?: return
        if (!hasAnyMask || isProcessing) return
        val strokesCopy = strokes.toList()
        val masksCopy = detectedMasks.toList()
        val sessionOrig = originalBitmap
        val model = selectedModel

        processingMessage = "${model.shortName} đang xóa vật thể..."
        isProcessing = true
        scope.launch {
            try {
                samDetector.releaseSessions()
                val result = inpainter.inpaint(
                    img, strokesCopy, masksCopy, model
                )
                if (sessionOrig === originalBitmap) {
                    while (imageHistory.size > historyIndex + 1) {
                        imageHistory.removeAt(imageHistory.lastIndex)
                    }
                    imageHistory.add(result)
                    if (imageHistory.size > maxHistory) {
                        imageHistory.removeAt(0)
                    }
                    historyIndex = imageHistory.lastIndex
                    currentImageToken = UUID.randomUUID().toString()
                    clearAllSelections()
                }
            } catch (e: Exception) {
                alertMessage = "Lỗi chạy AI: ${e.localizedMessage}"
            } finally {
                isProcessing = false
            }
        }
    }

    Scaffold(
        containerColor = Color(0xFF111318),
        topBar = {
            TopAppBar(
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = Color(0xFF181B22),
                    titleContentColor = Color.White
                ),
                title = {
                    Text(
                        text = "Magic Eraser",
                        fontSize = 18.sp,
                        fontWeight = FontWeight.SemiBold
                    )
                },
                navigationIcon = {
                    IconButton(
                        onClick = { launchPicker() },
                        enabled = !isProcessing
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.PhotoLibrary,
                            contentDescription = "Chọn ảnh",
                            tint = Color.White
                        )
                    }
                },
                actions = {
                    if (activeImage != null) {
                        IconButton(
                            enabled = !isProcessing,
                            onClick = {
                                scope.launch {
                                    shareBitmap(
                                        context, activeImage, isSourcePng
                                    )
                                }
                            }
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.Share,
                                contentDescription = "Chia sẻ",
                                tint = Color.White
                            )
                        }
                        IconButton(
                            enabled = !isProcessing,
                            onClick = {
                                scope.launch {
                                    val ok = saveToGallery(
                                        context, activeImage, isSourcePng
                                    )
                                    alertMessage = if (ok) {
                                        "Đã lưu ảnh vào Thư viện " +
                                            "(Pictures/MagicEraser)!"
                                    } else {
                                        "Không thể lưu ảnh vào Thư viện."
                                    }
                                }
                            }
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.Download,
                                contentDescription = "Lưu ảnh",
                                tint = Color.White
                            )
                        }
                    }
                }
            )
        }
    ) { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
        ) {
            if (activeImage == null) {
                EmptyStateView(onPick = { launchPicker() })
            } else {
                val displayBmp = if (showOriginal && originalBitmap != null) {
                    originalBitmap!!
                } else {
                    activeImage
                }

                Box(modifier = Modifier.weight(1f)) {
                    MaskCanvasView(
                        bitmap = displayBmp,
                        strokes = strokes,
                        detectedMasks = detectedMasks,
                        brushSizeRatio = brushRatio,
                        editorMode = editorMode,
                        zoomScale = zoomScale,
                        panOffset = panOffset,
                        isLocked = isProcessing,
                        showMasks = !showOriginal,
                        onZoomPanChange = { z, p ->
                            zoomScale = z
                            panOffset = p
                        },
                        onCommitStroke = { s ->
                            strokes.add(s)
                            undoStack.add(MaskEditType.STROKE)
                            clearRedo()
                        },
                        onTapDetectObject = { pt -> detectAtPoint(pt) },
                        onBoxDetectObject = { box -> detectInBox(box) }
                    )

                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(12.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        if (zoomScale > 1.02f) {
                            Surface(
                                shape = CircleShape,
                                color = Color(0xCC1F2430),
                                onClick = {
                                    if (!isProcessing) {
                                        zoomScale = 1f
                                        panOffset = Offset.Zero
                                    }
                                }
                            ) {
                                Row(
                                    modifier = Modifier.padding(
                                        horizontal = 12.dp,
                                        vertical = 8.dp
                                    ),
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    Icon(
                                        Icons.Rounded.FullscreenExit,
                                        contentDescription = null,
                                        tint = Color.White,
                                        modifier = Modifier.size(16.dp)
                                    )
                                    Spacer(Modifier.width(6.dp))
                                    Text(
                                        "Thu gọn",
                                        color = Color.White,
                                        fontSize = 12.sp,
                                        fontWeight = FontWeight.SemiBold
                                    )
                                }
                            }
                        } else {
                            Spacer(Modifier.width(1.dp))
                        }

                        if (historyIndex > 0) {
                            Surface(
                                shape = CircleShape,
                                color = Color(0xCC1F2430),
                                modifier = Modifier.pointerInput(Unit) {
                                    detectTapGestures(
                                        onPress = {
                                            showOriginal = true
                                            tryAwaitRelease()
                                            showOriginal = false
                                        }
                                    )
                                }
                            ) {
                                Row(
                                    modifier = Modifier.padding(
                                        horizontal = 12.dp,
                                        vertical = 8.dp
                                    ),
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    Icon(
                                        Icons.Rounded.Visibility,
                                        contentDescription = null,
                                        tint = if (showOriginal) {
                                            Color(0xFF60A5FA)
                                        } else {
                                            Color.White
                                        },
                                        modifier = Modifier.size(16.dp)
                                    )
                                    Spacer(Modifier.width(6.dp))
                                    Text(
                                        "Giữ để xem ảnh gốc",
                                        color = if (showOriginal) {
                                            Color(0xFF60A5FA)
                                        } else {
                                            Color.White
                                        },
                                        fontSize = 12.sp,
                                        fontWeight = FontWeight.SemiBold
                                    )
                                }
                            }
                        }
                    }

                    if (isProcessing) {
                        Box(
                            modifier = Modifier
                                .fillMaxSize()
                                .background(Color(0x88000000)),
                            contentAlignment = Alignment.Center
                        ) {
                            Surface(
                                shape = RoundedCornerShape(16.dp),
                                color = Color(0xEE222631)
                            ) {
                                Column(
                                    modifier = Modifier.padding(24.dp),
                                    horizontalAlignment =
                                        Alignment.CenterHorizontally
                                ) {
                                    CircularProgressIndicator(
                                        color = Color(0xFF60A5FA)
                                    )
                                    Spacer(Modifier.height(12.dp))
                                    Text(
                                        text = processingMessage,
                                        color = Color.White,
                                        fontSize = 14.sp,
                                        textAlign = TextAlign.Center
                                    )
                                }
                            }
                        }
                    }
                }

                ControlsPanel(
                    selectedModel = selectedModel,
                    onSelectModel = { selectedModel = it },
                    editorMode = editorMode,
                    onSelectMode = { editorMode = it },
                    brushRatio = brushRatio,
                    onBrushChange = { brushRatio = it },
                    canUndo = canUndo,
                    canRedo = canRedo,
                    hasAnyMask = hasAnyMask,
                    isProcessing = isProcessing,
                    onUndo = { undoAction() },
                    onRedo = { redoAction() },
                    onClear = { clearAllSelections() },
                    onRunErase = { runErase() }
                )
            }
        }
    }

    if (alertMessage != null) {
        AlertDialog(
            onDismissRequest = { alertMessage = null },
            confirmButton = {
                TextButton(onClick = { alertMessage = null }) {
                    Text("OK")
                }
            },
            title = { Text("Thông báo") },
            text = { Text(alertMessage ?: "") }
        )
    }
}

@Composable
private fun EmptyStateView(onPick: () -> Unit) {
    Column(
        modifier = Modifier.fillMaxSize(),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center
    ) {
        Icon(
            imageVector = Icons.Rounded.AutoFixHigh,
            contentDescription = null,
            tint = Color(0xFF3B82F6),
            modifier = Modifier.size(64.dp)
        )
        Spacer(Modifier.height(16.dp))
        Text(
            text = "Chọn một bức ảnh để bắt đầu",
            color = Color.White,
            fontSize = 17.sp,
            fontWeight = FontWeight.Medium
        )
        Spacer(Modifier.height(18.dp))
        Button(
            onClick = onPick,
            shape = CircleShape,
            colors = ButtonDefaults.buttonColors(
                containerColor = Color(0xFF2563EB),
                contentColor = Color.White
            ),
            contentPadding = PaddingValues(
                horizontal = 24.dp,
                vertical = 12.dp
            )
        ) {
            Text(
                text = "Mở Thư viện ảnh",
                fontSize = 15.sp,
                fontWeight = FontWeight.SemiBold
            )
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun ControlsPanel(
    selectedModel: InpaintingModel,
    onSelectModel: (InpaintingModel) -> Unit,
    editorMode: EditorMode,
    onSelectMode: (EditorMode) -> Unit,
    brushRatio: Float,
    onBrushChange: (Float) -> Unit,
    canUndo: Boolean,
    canRedo: Boolean,
    hasAnyMask: Boolean,
    isProcessing: Boolean,
    onUndo: () -> Unit,
    onRedo: () -> Unit,
    onClear: () -> Unit,
    onRunErase: () -> Unit
) {
    Surface(color = Color(0xFF181B22)) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 12.dp, vertical = 10.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            SingleChoiceSegmentedButtonRow(modifier = Modifier.fillMaxWidth()) {
                InpaintingModel.entries.forEachIndexed { idx, model ->
                    SegmentedButton(
                        selected = selectedModel == model,
                        onClick = { if (!isProcessing) onSelectModel(model) },
                        shape = SegmentedButtonDefaults.itemShape(
                            idx,
                            InpaintingModel.entries.size
                        ),
                        enabled = !isProcessing
                    ) {
                        Text(
                            text = model.displayName,
                            fontSize = 12.sp,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }
            }

            SingleChoiceSegmentedButtonRow(modifier = Modifier.fillMaxWidth()) {
                EditorMode.entries.forEachIndexed { idx, mode ->
                    SegmentedButton(
                        selected = editorMode == mode,
                        onClick = { if (!isProcessing) onSelectMode(mode) },
                        shape = SegmentedButtonDefaults.itemShape(
                            idx,
                            EditorMode.entries.size
                        ),
                        enabled = !isProcessing
                    ) {
                        Text(
                            text = mode.title,
                            fontSize = 12.sp,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }
            }

            when (editorMode) {
                EditorMode.BRUSH -> {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Icon(
                            Icons.Rounded.Circle,
                            contentDescription = null,
                            tint = Color(0xFF9CA3AF),
                            modifier = Modifier.size(10.dp)
                        )
                        Slider(
                            value = brushRatio,
                            onValueChange = onBrushChange,
                            valueRange = 0.01f..0.12f,
                            enabled = !isProcessing,
                            colors = SliderDefaults.colors(
                                thumbColor = Color.White,
                                activeTrackColor = Color(0xFF3B82F6)
                            ),
                            modifier = Modifier
                                .weight(1f)
                                .padding(horizontal = 8.dp)
                        )
                        Icon(
                            Icons.Rounded.Circle,
                            contentDescription = null,
                            tint = Color(0xFF9CA3AF),
                            modifier = Modifier.size(20.dp)
                        )
                    }
                }
                EditorMode.OBJECT_TAP -> {
                    Text(
                        text = "Khoanh tròn hoặc chạm vào vật thể " +
                            "để AI tự tách vùng",
                        color = Color(0xFF9CA3AF),
                        fontSize = 12.sp,
                        textAlign = TextAlign.Center,
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(vertical = 6.dp)
                    )
                }
                EditorMode.ZOOM -> {
                    Text(
                        text = "Kéo 1 ngón để di chuyển • Chụm 2 ngón " +
                            "để phóng to",
                        color = Color(0xFF9CA3AF),
                        fontSize = 12.sp,
                        textAlign = TextAlign.Center,
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(vertical = 6.dp)
                    )
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                ToolActionButton(
                    icon = Icons.Rounded.Undo,
                    label = "Hoàn tác",
                    enabled = canUndo && !isProcessing,
                    onClick = onUndo
                )
                ToolActionButton(
                    icon = Icons.Rounded.Redo,
                    label = "Làm lại",
                    enabled = canRedo && !isProcessing,
                    onClick = onRedo
                )
                ToolActionButton(
                    icon = Icons.Rounded.DeleteOutline,
                    label = "Xóa vùng",
                    enabled = hasAnyMask && !isProcessing,
                    onClick = onClear
                )

                Spacer(Modifier.weight(1f))

                Button(
                    onClick = onRunErase,
                    enabled = hasAnyMask && !isProcessing,
                    shape = CircleShape,
                    colors = ButtonDefaults.buttonColors(
                        containerColor = Color(0xFF2563EB),
                        contentColor = Color.White,
                        disabledContainerColor = Color(0xFF374151),
                        disabledContentColor = Color(0xFF9CA3AF)
                    ),
                    contentPadding = PaddingValues(
                        horizontal = 16.dp,
                        vertical = 10.dp
                    )
                ) {
                    Icon(
                        Icons.Rounded.AutoFixHigh,
                        contentDescription = null,
                        modifier = Modifier.size(18.dp)
                    )
                    Spacer(Modifier.width(6.dp))
                    Text(
                        text = "Xóa ngay",
                        fontWeight = FontWeight.SemiBold,
                        fontSize = 14.sp,
                        maxLines = 1
                    )
                }
            }
        }
    }
}

@Composable
private fun ToolActionButton(
    icon: ImageVector,
    label: String,
    enabled: Boolean,
    onClick: () -> Unit
) {
    val tint = if (enabled) Color.White else Color(0xFF6B7280)
    TextButton(
        onClick = onClick,
        enabled = enabled,
        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 4.dp)
    ) {
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            Icon(
                imageVector = icon,
                contentDescription = label,
                tint = tint,
                modifier = Modifier.size(20.dp)
            )
            Text(
                text = label,
                color = tint,
                fontSize = 11.sp,
                maxLines = 1
            )
        }
    }
}

private suspend fun loadBitmapFromUri(
    context: Context,
    uri: Uri
): Pair<Bitmap, Boolean> = withContext(Dispatchers.IO) {
    val mime = context.contentResolver.getType(uri)
    val isPng = mime == "image/png"
    val src = ImageDecoder.createSource(context.contentResolver, uri)
    val bmp = ImageDecoder.decodeBitmap(src) { decoder, info, _ ->
        decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
        val w = info.size.width
        val h = info.size.height
        val maxSide = max(w, h)
        if (maxSide > 3072) {
            val scale = 3072f / maxSide.toFloat()
            decoder.setTargetSize(
                max(1, (w * scale).roundToInt()),
                max(1, (h * scale).roundToInt())
            )
        }
    }
    bmp to isPng
}

private suspend fun saveToGallery(
    context: Context,
    bitmap: Bitmap,
    isPng: Boolean
): Boolean = withContext(Dispatchers.IO) {
    val ext = if (isPng) "png" else "jpg"
    val mime = if (isPng) "image/png" else "image/jpeg"
    val fmt = if (isPng) {
        Bitmap.CompressFormat.PNG
    } else {
        Bitmap.CompressFormat.JPEG
    }
    val name = "MagicEraser_${System.currentTimeMillis()}.$ext"
    val values = ContentValues().apply {
        put(MediaStore.Images.Media.DISPLAY_NAME, name)
        put(MediaStore.Images.Media.MIME_TYPE, mime)
        put(
            MediaStore.Images.Media.RELATIVE_PATH,
            "${Environment.DIRECTORY_PICTURES}/MagicEraser"
        )
        put(MediaStore.Images.Media.IS_PENDING, 1)
    }

    val resolver = context.contentResolver
    val uri = resolver.insert(
        MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
        values
    ) ?: return@withContext false

    try {
        resolver.openOutputStream(uri)?.use { out ->
            bitmap.compress(fmt, 95, out)
        } ?: return@withContext false

        values.clear()
        values.put(MediaStore.Images.Media.IS_PENDING, 0)
        resolver.update(uri, values, null, null)
        true
    } catch (_: Exception) {
        resolver.delete(uri, null, null)
        false
    }
}

private suspend fun shareBitmap(
    context: Context,
    bitmap: Bitmap,
    isPng: Boolean
) = withContext(Dispatchers.IO) {
    val dir = File(context.cacheDir, "shared")
    if (!dir.exists()) dir.mkdirs()
    val ext = if (isPng) "png" else "jpg"
    val mime = if (isPng) "image/png" else "image/jpeg"
    val fmt = if (isPng) {
        Bitmap.CompressFormat.PNG
    } else {
        Bitmap.CompressFormat.JPEG
    }
    val file = File(dir, "MagicEraser_share.$ext")
    FileOutputStream(file).use { out ->
        bitmap.compress(fmt, 95, out)
    }
    val uri = FileProvider.getUriForFile(
        context,
        "${context.packageName}.fileprovider",
        file
    )
    val intent = Intent(Intent.ACTION_SEND).apply {
        type = mime
        putExtra(Intent.EXTRA_STREAM, uri)
        addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    }
    withContext(Dispatchers.Main) {
        context.startActivity(Intent.createChooser(intent, "Chia sẻ ảnh"))
    }
}
