# Package for Red Hat Enterprise Linux 9 and 10, AlmaLinux, and Rocky Linux.
# build/build_rpm.sh gives app_version and app_folder (the finished application of build/build_redhat.sh).

Name:           digiterra
Version:        %{app_version}
Release:        1
Summary:        Data exploration and machine learning on tables
License:        MIT
URL:            https://github.com/rowanterra/DiGiTerra
ExclusiveArch:  x86_64

# The application has its own Python and libraries. The search for requirements would name them all,
# and other packages must not take these libraries from here.
AutoReqProv:    no
Requires:       glibc >= 2.34
# What the window library (Qt WebEngine) takes from the system on X11 and on Wayland. The names of
# the libraries are the same on versions 9 and 10. build/check_rpm.sh finds one that is not here.
Requires:       libasound.so.2()(64bit)
Requires:       libbrotlidec.so.1()(64bit)
Requires:       libdbus-1.so.3()(64bit)
Requires:       libEGL.so.1()(64bit)
Requires:       libexpat.so.1()(64bit)
Requires:       libfontconfig.so.1()(64bit)
Requires:       libfreetype.so.6()(64bit)
Requires:       libgbm.so.1()(64bit)
Requires:       libGL.so.1()(64bit)
Requires:       libglib-2.0.so.0()(64bit)
Requires:       libgssapi_krb5.so.2()(64bit)
Requires:       libnspr4.so()(64bit)
Requires:       libnss3.so()(64bit)
Requires:       libudev.so.1()(64bit)
Requires:       libwayland-client.so.0()(64bit)
Requires:       libwayland-cursor.so.0()(64bit)
Requires:       libwayland-egl.so.1()(64bit)
Requires:       libX11.so.6()(64bit)
Requires:       libX11-xcb.so.1()(64bit)
Requires:       libxcb.so.1()(64bit)
Requires:       libXcomposite.so.1()(64bit)
Requires:       libXdamage.so.1()(64bit)
Requires:       libXext.so.6()(64bit)
Requires:       libXfixes.so.3()(64bit)
Requires:       libxkbcommon.so.0()(64bit)
Requires:       libxkbcommon-x11.so.0()(64bit)
Requires:       libxkbfile.so.1()(64bit)
Requires:       libXrandr.so.2()(64bit)
Requires:       libXtst.so.6()(64bit)
Requires:       hicolor-icon-theme

# The files are finished: no stripping, no debug package, and no links by build ID.
%global debug_package %{nil}
%global _build_id_links none
%global __os_install_post %{nil}
%global _binary_payload w6T0.xzdio

%description
DiGiTerra is a graphical interface for data exploration and machine learning on
tabular data (CSV, delimited text, Excel, and Parquet files). The package has
Python and every library that DiGiTerra uses.

%install
mkdir -p %{buildroot}/opt %{buildroot}%{_bindir} %{buildroot}%{_datadir}/applications
cp -a %{app_folder} %{buildroot}/opt/DiGiTerra
ln -s /opt/DiGiTerra/DiGiTerra %{buildroot}%{_bindir}/digiterra
for size in 32 48 64 128 256; do
    install -D -m 644 %{_sourcedir}/app_icon_$size.png %{buildroot}%{_datadir}/icons/hicolor/${size}x$size/apps/digiterra.png
done
install -m 644 %{_sourcedir}/digiterra.desktop %{buildroot}%{_datadir}/applications/digiterra.desktop

%files
%defattr(-,root,root,-)
/opt/DiGiTerra
%{_bindir}/digiterra
%{_datadir}/applications/digiterra.desktop
%{_datadir}/icons/hicolor/*/apps/digiterra.png
