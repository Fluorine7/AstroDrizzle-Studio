#pragma once

#include "astro.hpp"
class QWidget;

QString chooseExportPath(QWidget *parent, const QString &sourcePath, const astro::Image &image,
                         const astro::Settings &settings);
void rememberExportDirectory(const QString &savedFile);
